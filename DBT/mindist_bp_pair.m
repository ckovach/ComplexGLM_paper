
function [pairs_sort,W,tour] = mindist_bp_pair(X)

% Create bipolar rereferencing by minimizing the distance betwen bipolar
% pairs. Using the traveling salesman solution.

tri = delaunayn(X);
idx=[];
for k = 1:size(X,1)
    
    q = tri==k;
    geti = find(any(q,2));
    trk = tri(geti,:);
    connections = unique(trk(trk>k));   
    connections(:,2) = k;
    
    idx = cat(1,idx,connections);
end
%idx = nchoosek(1:size(X,1),2);

G = graph(idx(:,1),idx(:,2));
dist = sqrt(sum((X(idx(:,1),:) - X(idx(:,2),:)).^2,2));
lendist = length(dist);

tsp = optimproblem;
trips = optimvar('trips',lendist,1,'Type','integer','LowerBound',0,'UpperBound',1);
tsp.Objective = dist'*trips;

nStops = size(X,1);

Aeq = spalloc(nStops,length(idx),nStops*(nStops-1)); % Allocate a sparse matrix
for ii = 1:nStops
    whichIdxs = (idx == ii); % Find the trips that include stop ii
    whichIdxs = sparse(sum(whichIdxs,2)); % Include trips where ii is at either end
    Aeq(ii,:) = whichIdxs'; % Include in the constraint matrix
end
beq = 2*ones(nStops,1);
intcon = 1:lendist;
lb = zeros(lendist,1);
ub = ones(lendist,1);
% 
% constr2trips = optimconstr(nStops,1);
% for stop = 1:nStops
%     whichIdxs = outedges(G,stop); % Identify trips associated with the stop
%     constr2trips(stop) = sum(trips(whichIdxs)) == 2;
% end
% tsp.Constraints.constr2trips = constr2trips;

opts = optimoptions('intlinprog','Display','off');
% tspsol = solve(tsp,'options',opts);
% tspsol.trips = logical(round(tspsol.trips));
 [x_tsp,costopt,exitflag,output] = intlinprog(dist,intcon,[],[],Aeq,beq,lb,ub,opts);
 x_tsp = logical(round(x_tsp));
Gsol = graph(idx(x_tsp,1),idx(x_tsp,2));
% tspsol.trips = logical(round(x_tsp));
% Gsol = graph(idx(tspsol.trips,1),idx(tspsol.trips,2));

%     % Visualize result
%     hGraph = plot(G,'XData',X(:,1),'YData',X(:,2),'ZData',X(:,3),'LineStyle','none','NodeLabel',{});
%     hGraph.LineStyle = 'none'; % Remove the previous highlighted path
%     highlight(hGraph,Gsol,'LineStyle','-')
%     drawnow

tourIdxs = conncomp(Gsol);
numtours = max(tourIdxs); % Number of subtours
fprintf('# of subtours: %d\n',numtours);

% Index of added constraints for subtours
k = 1;
A = spalloc(0,lendist,0); % Allocate a sparse linear inequality constraint matrix
b = [];
while numtours > 1 % Repeat until there is just one subtour
   b = [b;zeros(numtours,1)]; % allocate b
    A = [A;spalloc(numtours,lendist,nStops)]; % A guess at how many nonzeros to allocate
    for ii = 1:numtours
        rowIdx = size(A,1) + 1; % Counter for indexing
        subTourIdx = find(tourIdxs == ii); % Extract the current subtour
%         The next lines find all of the variables associated with the
%         particular subtour, then add an inequality constraint to prohibit
%         that subtour and all subtours that use those stops.
        variations = nchoosek(1:length(subTourIdx),2);
        for jj = 1:length(variations)
            whichVar = (sum(idx==subTourIdx(variations(jj,1)),2)) & ...
                       (sum(idx==subTourIdx(variations(jj,2)),2));
            A(rowIdx,whichVar) = 1;
        end
        b(rowIdx) = length(subTourIdx) - 1; % One less trip than subtour stops
    end

    % Try to optimize again
    [x_tsp,costopt,exitflag,output] = intlinprog(dist,intcon,A,b,Aeq,beq,lb,ub,opts);
    x_tsp = logical(round(x_tsp));
    Gsol = graph(idx(x_tsp,1),idx(x_tsp,2));
    
%     % Visualize result
%     hGraph.LineStyle = 'none'; % Remove the previous highlighted path
%     highlight(hGraph,Gsol,'LineStyle','-')
%     drawnow
    
    % How many subtours this time?
    tourIdxs = conncomp(Gsol);
    numtours = max(tourIdxs); % number of subtours
    fprintf('# of subtours: %d\n',numtours)   
end

pairs = table2array(Gsol.Edges);
%  pairs = cat(1,pairs,pairs(:,[2,1]));
%  [~,unqi] = unique(pairs(:,1));
% pairs = pairs(unqi,:);
% % 
% h = hist(pairs(:,1),1:size(X,1));
% while any(h>1|h==0)
%     fi = find(h>1|h==0);
%     k = ceil(rand*length(fi));
%     
%     pairs(k,:) = pairs(k,[2 1]);
%     h = hist(pairs(:,1),1:size(X,1));
%     sum(h>1)
% end
tour = pairs(1,:);
nexttrip = pairs(1,:);
for k = 2:length(pairs)
    nexttrip = pairs(any(pairs==tour(k),2) & ~all(pairs==nexttrip,2),:);
    tour(k+1) = nexttrip(nexttrip~=tour(k));
end
pairs_sort = [tour(1:end-1);tour(2:end)]';
[~,srti] = sort(pairs_sort(:,1));
pairs_sort = pairs_sort(srti,:);
W=zeros(size(X,1),size(pairs_sort,1));
W(pairs_sort(:,1)+(0:size(pairs_sort,1)-1)'*size(W,1))=1;
W(pairs_sort(:,2)+(0:size(pairs_sort,1)-1)'*size(W,1))=-1;