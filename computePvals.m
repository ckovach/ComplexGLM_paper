function pvals =computePvals(surrog,oridat,tail)

a =size(surrog);
ndim=length(a);

surrog = sort(surrog, ndim); % sort last dimension

if ndim == 1
    surrog(end+1) = oridat;
elseif ndim == 2
    surrog(:,end+1) = oridat;
elseif ndim == 3
    surrog(:,:,end+1) = oridat;
else
    surrog(:,:,:,end+1) = oridat;
end

[tmp idx] = sort( surrog, ndim );
[tmp mx]  = max( idx,[], ndim);

len = size(surrog,  ndim );
pvals = 1-(mx-0.5)/len;
if tail==2
    pvals = min(pvals, 1-pvals);
    pvals = 2*pvals;
end