function [outCoh] = dbtcohsurr(x,y,fs,bw,nperm)

subtract_mean = false;
dbtargs = {'remodphase',subtract_mean,'upsampleFx',13,'shoulder',1,'lowpass',1};
dbx = dbt(x,fs,bw,dbtargs{:});
dby = dbt(y,fs,bw,dbtargs{:});

% detect any outlier trial

keepT = dbx.time < dbx.Norig/dbx.fullFS;

mad = @(x)median(abs(x-median(x)));

mad_threshold = 10;

powx = sum(abs(dbx.blrep).^2,2);
powy = sum(abs(dby.blrep).^2,2);

logx = log(powx);
logy = log(powy);
xmad = mad(logx(keepT,:));
ymad = mad(logy(keepT,:));
outliers =abs(logx-median(logx(keepT,:)))./xmad > mad_threshold | abs(logy-median(logy(keepT,:)))./ymad >mad_threshold;
keepT = keepT & ~outliers;

AX = dbx.blrep(keepT,:,:);
AY = dby.blrep(keepT,:,:);


w = dbx.frequency;

coh =nan(1,length(w));
phAngle =nan(size(AX));
Parpval =nan(1,length(w));
cohSurr =nan(length(w),nperm);
ParDf =nan(1,length(w));


if subtract_mean
    AX = AX-mean(AX);
    AY = AY-mean(AY);
end

%Compute coherence
coh = mean(AX.*conj(AY))./sqrt(mean(abs(AX).^2).*mean(abs(AY).^2));
phAngle= angle(AX.*conj(AY));
% [~,~,Parpval2] = complexglm(AX,AY,'diagonly',true,'intercept',false)
% compute actual coherence
for i = 1:length(dbx.frequency)
    blx = squeeze(AX(:,i,:));
    bly = squeeze(AY(:,i,:));
    
    % theta =angle(blx)-angle(bly);
    % phAngle(:,i) =theta;
    % coh(1,i) =abs(computeCoherence(blx,bly));
    [~,~,Parpval(1,i),~,~,~,~,ParDf(1,i)] = complexglm(bly,blx,'diagonly',true,'intercept',false);
end

% compute surrogate coherence
for permi = 1:nperm
    rp=randi(size(AX,1),1);
    AXsurr = circshift(AX,rp,1);  % shift by a random duration the time dimension
    AYsurr = AY;
    for i = 1:length(dbx.frequency)
        bxsurr = squeeze(AXsurr(:,i,:));
        bysurr = squeeze(AYsurr(:,i,:));
        cohSurr(i,permi) =abs(computeCoherence(bxsurr,bysurr));
    end
end

% remove negative frequencies
idx_pos =find(w >=0);
phAngle =phAngle(:,idx_pos);
coh =coh(idx_pos);
cohSurr =cohSurr(idx_pos,:);
w =w(idx_pos);

Parpval =Parpval(idx_pos);
ParpvalFDR =fdr(Parpval);
ParDf = ParDf(idx_pos);

pvals =computePvals(cohSurr,coh,2);
pvalFDR =fdr(pvals(:));

[clusters, p_values, z_sums, permutation_distribution] = ClusterCorrection_meg(cohSurr',coh,0.05,1);

outCoh.dbtCoh.coh =coh;
outCoh.dbtCoh.f =w;
outCoh.dbtCoh.perMethod.pvals =pvals;
outCoh.dbtCoh.perMethod.pvalsFDR =pvalFDR;
outCoh.dbtCoh.perMethod.surrdist = cohSurr;
outCoh.dbtCoh.perMethod.clusterCorr.pvals =p_values;
outCoh.dbtCoh.perMethod.clusterCorr.clusters =clusters;
outCoh.dbtCoh.ParTest.pval =Parpval;
outCoh.dbtCoh.ParTest.df = ParDf;
outCoh.dbtCoh.ParTest.pvalFDR=ParpvalFDR;
outCoh.dbtCoh.phaseAngle =phAngle;

end


function coh =computeCoherence(blx,bly)
subtract_mean =true;
csp = blx'*bly;
if subtract_mean
    csp= csp - sum(blx)'*mean(bly);
end
coh =diag(sum(abs(blx).^2).^-.5)*csp*diag(sum(abs(bly).^2).^-.5);
end


 
