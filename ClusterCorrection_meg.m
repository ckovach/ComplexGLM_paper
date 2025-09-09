function  [clusters, p_values, z_sums, permutation_distribution] = ClusterCorrection_meg(permuted_vals,realmean,...
    p_threshold,two_sided)

% permuted_vals: numSurrogates x dimensions of real values
% realmean = real values (1D or 2D);
% p_threshold = cluster defining threshold
% two-sided : yes or no
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

num_clusters =inf;
num_permutations =size(permuted_vals,1);


z_value_vector = (realmean-squeeze(mean(permuted_vals))) ./ squeeze(std(permuted_vals));
zThreshold =abs(norminv(p_threshold));

clusters = cell(1);
p_values = ones(1);

% Find the above-threshold clusters:
CC = bwconncomp(z_value_vector > zThreshold);
cMapPrimary = zeros(size(z_value_vector));
zSumPrimary = zeros(CC.NumObjects,1);
for i=1:CC.NumObjects
    cMapPrimary(CC.PixelIdxList{i}) = i;
    zSumPrimary(i) = sum(z_value_vector(CC.PixelIdxList{i}));
end

if two_sided % Also look for negative clusters
    n = CC.NumObjects;
    CC = bwconncomp(z_value_vector < -zThreshold,4);
    for i=1:CC.NumObjects
        cMapPrimary(CC.PixelIdxList{i}) = n+i;
        zSumPrimary(n+i) = sum(z_value_vector(CC.PixelIdxList{i}));
    end
end

[~,zSumIdx] = sort(abs(zSumPrimary),'descend');
zSumPrimary = zSumPrimary(zSumIdx);

% RUN PERMUTATIONS
permutation_distribution = zeros(num_permutations,1);
for p = 1:num_permutations
    z_value_vector = squeeze((permuted_vals(p,:,:)-mean(permuted_vals,1)) ./ std(permuted_vals,[],1) );
    CC = bwconncomp(z_value_vector > zThreshold);
    zSum = zeros(CC.NumObjects,1);
    for i=1:CC.NumObjects
        zSum(i) = sum(z_value_vector(CC.PixelIdxList{i}));
    end
    
    if two_sided % Also look for negative clusters
        n = CC.NumObjects;
        CC = bwconncomp(z_value_vector < -zThreshold);
        for i=1:CC.NumObjects
            zSum(n+i) = sum(z_value_vector(CC.PixelIdxList{i}));
        end
    end
    
    if isempty(zSum)
        permutation_distribution(p) = 0;
    else
        [~,idx] = max(abs(zSum));
        permutation_distribution(p) = zSum(idx);
    end
end

%% DETERIMNE SIGNIFICANCE
for clustIdx = 1:min(num_clusters,length(zSumPrimary))
    if two_sided
        ii = sum(abs(permutation_distribution) >= abs(zSumPrimary(clustIdx)));
    else
        ii = sum(permutation_distribution >= zSumPrimary(clustIdx));
    end
    
    clusters{clustIdx} = find(cMapPrimary == zSumIdx(clustIdx));
    p_values(clustIdx) = (ii+1) / (num_permutations+1);
end

% return regular arrays if only one cluster is requested
z_sums = zSumPrimary;
if num_clusters == 1
    clusters = clusters{1};
    permutation_distribution = permutation_distribution{1};
end