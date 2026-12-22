function fmgm_iteration_probe(input_path, output_path, author_dir, mode, audit_detail, pair_cap, block_cap)
  if nargin < 4, mode = 'paper'; end
  if nargin < 5, audit_detail = false; end
  if nargin < 6, pair_cap = 100; end
  if nargin < 7, block_cap = 100; end
  if ~strcmp(mode,'paper') || pair_cap ~= 100 || block_cap ~= 100 || audit_detail
    error('Unknown FMGM protocol');
  end
  addpath(fullfile(author_dir, 'fmgm', 'utils'));
  if exist('OCTAVE_VERSION', 'builtin') && ~exist('pdist2', 'file')
    addpath(fullfile(author_dir, 'octave-compat'));
  end
  doc = jsondecode(fileread(input_path));
  points = doc.points;
  if ~iscell(points)
    nviews = size(points,1);
    raw = points;
    points = cell(nviews,1);
    for i = 1:nviews, points{i} = squeeze(raw(i,:,:)); end
  end
  nv = numel(points);
  sizes = cellfun(@(p)size(p,1),points);
  n0 = min(sizes);
  author = strcmp(mode,'author_equal_regression');
  if n0 < 3 || (author && any(sizes ~= n0))
    error('The published solver protocol preserves the existing author Delaunay domain');
  end
  H = cell(nv,1); F = cell(nv,1); V = cell(nv,1); D = cell(nv);
  for i = 1:nv
    p = points{i};
    if size(p,2) ~= 2 || any(~isfinite(p(:))) || size(unique(p,'rows'),1) ~= size(p,1) || rank(p-p(1,:))<2
      error('The view is outside the verified nondegenerate Delaunay domain');
    end
    [H{i}, F{i}] = construct_graph(p,3,[]);
    V{i} = [H{i}{1,1},H{i}{1,2}];
  end
  for i = 1:nv
    for j = 1:nv
      if i ~= j
        [D{i,j},~,~] = factorized(H{i},H{j},similarity_gen(F([i,j])));
      end
    end
  end
  pair = cell(nv);
  pair_iterations = zeros(nv);
  pair_details = {};
  block_details = {};
  for i = 1:nv
    pair{i,i} = eye(sizes(i));
    for j = i+1:nv
      gradient = @(X) V{i} * (D{i,j} .* (V{i}' * X * V{j})) * V{j}';
      [pair{i,j},pairs_steps,det] = rrwm(zeros(sizes(i),sizes(j)),gradient,1e-4,false,mode,pair_cap);
      if ~audit_detail, det=rmfield(det,'discrete'); end
      det.pair = [i-1,j-1];
      pair_details{end+1} = det;
      pair_iterations(i,j) = pairs_steps;
      pair{j,i} = pair{i,j}';
      check_injection(pair{i,j});
    end
  end
  candidates = find(sizes==n0);
  residual = inf(1,nv);
  for k = reshape(candidates,1,[])
    errors = [];
    for i = 1:nv
      for j = i+1:nv
        diff = pair{i,j} - pair{i,k} * pair{k,j};
        if author
          errors(end+1) = sqrt(sum(abs(diff(:)))/2);
        else
          errors(end+1) = 2*sum(diff(:).^2);
        end
      end
    end
    if author
      residual(k) = sum(errors);
    else
      diagonal_error = sum(sizes-n0);
      residual(k) = sqrt(sum(errors)+diagonal_error);
    end
  end
  [~,anchor] = min(residual);
  U = pair(:,anchor);
  initial = U;
  score = objective(U,D,V);
  scores = score;
  steps = zeros(1,2);
  fixed = false(1,2);
  for phase = 1:2
    for pass = 1:100
      before = U;
      for i = [1:anchor-1,anchor+1:nv]
        neighbors = [1:i-1,i+1:nv];
        if phase==1
          orders = {neighbors};
        else
          orders = num2cell(neighbors);
        end
        for k = 1:numel(orders)
          gradient = @(X) block_gradient(X,i,orders{k},U,D,V);
          [proposed,~,det] = rrwm(U{i},gradient,1e-3,true,mode,block_cap);
          if ~audit_detail, det=rmfield(det,'discrete'); end
          det.pass = pass;
          det.phase = phase;
          det.view = i-1;
          det.neighbors = orders{k}-1;
          det.objective_before = score;
          det.objective_proposed = score;
          det.accepted_change = false;
          check_injection(proposed);
          if ~isequal(proposed,U{i})
            candidate = U;
            candidate{i} = proposed;
            next_score = objective(candidate,D,V);
            det.objective_proposed = next_score;
            if next_score >= score
              det.accepted_change = true;
              score = next_score;
              U = candidate;
              scores(end+1) = score;
            end
          end
          block_details{end+1} = det;
        end
      end
      steps(phase) = pass;
      if author
        % Mirrors author FMGM.m convergence loop (the first graph is not compared).
        same = isequal(before(2:end),U(2:end));
      else
        same = isequal(before,U);
      end
      if same
        fixed(phase) = true;
        break;
      end
    end
  end
  universe = zeros(n0,nv);
  for i=1:nv
    check_injection(U{i});
    [~, indices] = max(U{i},[],1);
    universe(:,i) = indices'-1;
  end
  groups = cell(1,n0);
  for k=1:n0
    groups{k} = [(0:nv-1)',universe(k,:)'];
  end
  singleton_count=0;
  for i=1:nv
    for idx=find(sum(U{i},2)==0)'
      groups{end+1} = {{i-1,idx-1}};
      singleton_count=singleton_count+1;
    end
  end
  result = struct('status','VALID','method','FMGM_RECTANGULAR','mode',mode, ...
                  'sizes',reshape(sizes,1,[]),'universe_size',n0,'universe_rows',universe, ...
                  'groups',{groups},'singleton_count',singleton_count,'anchor_view',anchor-1, ...
                  'initial_residuals',residual,'initial_objective',scores(1),'final_objective',score, ...
                  'objective_history',{num2cell(scores)},'outer_steps',steps,'fixed_point_by_phase',fixed);
  result.pair_cap=pair_cap; result.block_cap=block_cap;
  result.pair_trace=pair_details; result.block_trace=block_details;
  if audit_detail
    result.pairwise_blocks=pair;
    result.pairwise_inner_steps=pair_iterations;
    result.initial_universe_maps=initial;
    result.final_universe_maps=U;
    if author
      dummy=ones(n0,nv);
      [author_pairs,~]=PairWiseMatch(D,V,dummy);
      [author_rows,~]=FMGM(D,V,author_pairs,dummy);
      for i=1:nv
        for j=1:nv
          assert(isequal(pair{i,j},author_pairs((i-1)*n0+1:i*n0,(j-1)*n0+1:j*n0)));
        end
      end
      assert(isequal(universe,author_rows-1));
      result.author_pairwise_blocks_exact=true;
      result.author_universe_rows_exact=true;
    end
  end
  output=fopen(output_path,'w');
  if output < 0, error('Cannot write FMGM native prediction'); end
  close_output=onCleanup(@()fclose(output));
  fwrite(output,jsonencode(result),'char');
end

function [assigned,t,detail] = rrwm(shape,gradient,tol,is_universe,mode,limit)
  X=ones(size(shape));
  author=strcmp(mode,'author_equal_regression');
  canonical=strcmp(mode,'cited_rrwm_transition');
  unit_walk=strcmp(mode,'unit_walk_mass');
  literal=strcmp(mode,'literal_unscaled');
  if is_universe || canonical || unit_walk, X=X/sum(X(:)); end
  max_degree=1;
  if canonical
    deg=2*gradient(ones(size(shape)));
    max_degree=max(deg(:));
    assert(isfinite(max_degree) && max_degree>0,'No affinity-preserving transition');
  end
  recent={X}; lastcol=[];
  reached=false; balance_caps=0; balance_delta=[]; balance_steps=[];
  for t=1:limit
    dX=gradient(X);
    if ~author, dX=2*dX; end
    dX=dX/max_degree;
    peak=max(dX(:));
    if ~isfinite(peak) || peak<=0
      error('FMGM RRWM gradient has no finite positive normalization');
    end
    Y=exp(30*dX/peak);
    if author
      Y=constrain2way(Y);
    else
      [Y,balance_steps,balance_delta]=balance(Y);
      balance_caps=balance_caps+(balance_delta>=1e-5);
    end
    if ~literal, Y=Y/sum(Y(:)); end
    if author && ~is_universe
      forward=X;
    else
      forward=dX;
    end
    if unit_walk, forward=forward/sum(forward(:)); end
    mass=sum(forward(:));
    new=.2*forward+.8*Y;
    if ~literal, new=new/sum(new(:)); end
    if any(~isfinite(new(:))), error('Literal no-normalization iteration is nonfinite'); end
    delta=max(abs(X(:)-new(:)));
    X=new;
    distances=zeros(1,numel(recent));
    for k=1:numel(recent)
      prior=recent{end+1-k};
      distances(k)=max(abs(X(:)-prior(:)));
    end
    recent{end+1}=X;
    if numel(recent)>7, recent=recent(end-6:end); end
    lastcol(end+1)=delta;
    if numel(lastcol)>9, lastcol=lastcol(end-8:end); end
    if delta<tol
      reached=true;
      break;
    end
  end
  assigned=lap_solver(X);
  period=0;
  if ~reached && numel(distances)>=4 && numel(lastcol)>=7
    for k=2:4
      now=recent{end-1}; before=recent{end-1-k};
      if distances(k)<1e-10 && max(abs(now(:)-before(:)))<1e-10 && all(lastcol(end-k+1:end)>tol)
        period=k;
        break;
      end
    end
  end
  if reached
    stop='TOLERANCE';
  elseif period
    stop=['PERIOD_',int2str(period),'_AT_CAP'];
  else
    stop='CAP_UNRESOLVED';
  end
  prev_jump_mass=sum(Y(:));
  detail=struct('steps',t,'tol',tol,'last_delta',delta,'reason',stop,'atlas_distances',distances, ...
      'last_delta_log10',log10(max(delta,realmin)),'state_mass_log10',log10(max(sum(X(:)),realmin)), ...
      'recent_deltas',lastcol,'observed_period',period,'shape',size(shape),'walk_mass',mass, ...
      'jump_mass',prev_jump_mass,'total_state_mass',sum(X(:)),'transition_max_degree',max_degree, ...
      'effective_alpha',.2*mass/(.2*mass+.8*prev_jump_mass),'discrete',assigned, ...
      'balance_cap_hits',balance_caps,'balance_final_steps',balance_steps,'balance_final_delta',balance_delta);
end

function [X,t,delta] = balance(X)
  for t=1:100
    prior = X;
    X=X./(sum(X,2)+1e-5);
    X=X./(sum(X,1)+1e-5);
    delta=mean(abs(X(:)-prior(:)));
    if delta<1e-5, break; end
  end
end

function value = block_gradient(X,i,neighbors,U,D,V)
  value=zeros(size(X));
  for j=neighbors
    Z=V{i}'*(X*U{j}')*V{j};
    value=value+V{i}*(D{i,j}.*Z)*V{j}'*U{j};
  end
end

function value = objective(U,D,V)
  value=0;
  for i=1:numel(V)
    for j=[1:i-1,i+1:numel(V)]
      Z=V{i}'*(U{i}*U{j}')*V{j};
      term=D{i,j}.*Z.^2;
      value=value+sum(term(:));
    end
  end
end

function check_injection(X)
  assert(all(X(:)==0|X(:)==1));
  assert(all(sum(X,1)<=1) && all(sum(X,2)<=1));
  assert(sum(X(:))==min(size(X)));
end
