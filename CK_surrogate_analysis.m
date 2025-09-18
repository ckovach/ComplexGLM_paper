%% For varying coherence (only run this if you want to test/otherwise please go to next section and load saved results)
Fs = 500;          % Sampling frequency (Hz)
resamp = 50;

rng(123); %Fix the random seed

%testsig = 'orig'; %Original belt signal
testsig = 'uncorr'; %Same spectrum  but decorrelated at the TFD timescale

permtest = 'circshift_A'; %Circular shift TF coefficients in time
%permtest = 'circshift_X'; %Circular shift original signal

permtest = 'phaserand'; %Randomize phase of TF coefficients

nperm = 2e3;

test_coherence = .01:.005:.99;
bw = .5;

% test with actual belt signal
load('testData.mat');
x = resample(x(:),1,resamp);


% simulated data (if you want to test this then comment the load testdata portion )
% t = 0:1/Fsrs:600-1/Fsrs;  % Time vector (10 minute duration)
% f_br = 0.3;             % Frequency of breathing)
% x = sin(2*pi*f_br*t);
%target_coherence = 0.55; % Desired coherence value (between 0 and 1)

Fsrs = Fs./resamp;


t = ((0:length(x) - 1) / Fsrs)';

upsampFx = 3;

switch permtest
     case 'circshift_A'
         upsampleTx = 1;
    otherwise
        upsampleTx = 0;
end
dbt_args = {bw,'lowpass',1,'upsampleFx',upsampFx,'bwtol',Inf,'upsampleTx',upsampleTx};

dbxuncorr = dbt(x(:),Fsrs,bw*2,dbt_args{2:end},'upsampleTx',0,'upsampleFx',0,'shoulder',0);
dbxuncorr.blrep = dbxuncorr.blrep.*exp(1i*2*pi*rand(size(dbxuncorr.blrep)));
xuncorr = dbx.signal;
switch testsig
    case'uncorr'
        x = xuncorr;
end

%%% getbrate is unreliable for noisy signals, so will just use peak frequency in
%%% the PSD
% RespPeriod = getbrate(x,Fsrs);
% f_br = 1./RespPeriod;

dbx = dbt(x(:),Fsrs,dbt_args{:});
%xuncorr = dbx.signal;

[mx,mxi] = max(sum(abs(dbx.blrep).^2));

f_br = dbx.frequency(mxi);

%br_fr = dbx.frequency(mxi);

%Setting noise SD so that peak coherence is near the target value. 
%Because sum(x.^2) = sum(abs(AX(:)).^2), multiply power at the peak by
%number of frequency bins (columns) in AX and then divide by number of samples in x. 
noiseSD = sqrt((1./test_coherence.^2-1).*mx*Fsrs/2/bw.*(upsampFx+1)./length(x));

%Generate test signals
Y = x+randn([size(x,1),length(noiseSD)]).*noiseSD;


dbY = dbt(Y,Fsrs,dbt_args{:});
dbX = dbt(x,Fsrs,dbt_args{:});


AX = dbX.blrep;
AY = dbY.blrep;
switch permtest
    case 'circshift_A' %Circular sHift the TF coefficients in time
        if size(AX,1) < nperm % Might as well just draw one sample from every permutation in this case.
            rshifts = 1:size(AX,1);
        else
            rshifts = randi(size(AX,1),nperm,1);
        end
        
        % Do circular shifting through convolution
        %Generate randomly delayed impulses
        D = permute((1:size(AX,1))==rshifts(:),[2 3 4 1]); %time x freq x coherence level x permutations
        %Convolve with original
        AXsurr = ifft(fft(AX).*fft(D));
    case 'circshift_X' %Circularshift the original time series
            rshifts = randi(size(x,1),nperm,1);
            D = (1:size(x,1))'==rshifts';
            xshift = real(ifft(fft(x).*fft(D)));
            dbXshift =dbt(xshift,Fsrs,dbt_args{:});
            AXsurr = permute(dbXshift.blrep,[1 2 4 3]);
    case 'phaserand' %RAndomize TF coefficient phase
        
        %Simply randomize the phase of coefficient values
        PHr = exp(1i*2*pi*rand([size(AX) 1 nperm]));
        AXsurr = AX.*PHr;
end

cohfun = @(x,y)squeeze(abs(sum(x.*conj(y)))./sqrt(sum(abs(x).^2).*sum(abs(y).^2)));
coh = cohfun(AX,AY);
%%% All of the surrogate coherence values
cohsurr = cohfun(AXsurr,AY);

pvsurr = mean(coh<=cohsurr,3);



for cohi = 1:length(test_coherence)

    [b,dev,pval] = complexglm(AX(1:upsampleTx+1:end,:),AY(1:upsampleTx+1:end,:,cohi),'diagonly',true,'intercept',false);
    bb(:,cohi) = diag(b);
    devs(:,cohi) = dev;
%    pvals(:,cohi) = pval; % complexglm does not use the correct df but
                           %    returns the correct deviance
    pvals(:,cohi) = 1-chi2cdf(dev,2);
end
    
fn = sprintf('CK_surrogate_out_%s_%s.mat',testsig,permtest);

fid = fopen([mfilename,'.m'],'r');
COM = fread(fid,'uchar=>char')';
fclose(fid)


minp = 1./nperm;

histdim = [50 1000];
out = struct('coh',coh,'surrogate_pvals',pvsurr,'glmpval',pvals,'devs',devs,'freq',dbX.frequency,'coh_surrogate',cohsurr,'COM',COM);


[H,c] = hist3([coh(:),-log10(pvals(:)+minp)],histdim);
Hn = H./sum(H,2);
out.m_glm_pval = Hn*c{2}';
out.p_glm_sig = Hn*(c{2}>-log10(.05))';

[H2,c] = hist3([coh(:),-log10(pvsurr(:)+minp)],histdim);
Hn2 = H2./sum(H2,2);
out.m_surr_pval = Hn2*c{2}';
out.p_surr_sig = Hn2*(c{2}>-log10(.05))';


save(fn,'-struct','out')

%%
figure, 
subplot(2,1,1)
plot(c{1},out.m_glm_pval);
hold on, 
plot(c{1},out.m_surr_pval)
ylabel 'Mean -log10(pval)'
title(sprintf('Test comparison with %s signal and %s test',testsig,regexprep(permtest,'_','\\_')))
legend({'GLM',sprintf('Perm test: %s',permtest)})
subplot(2,1,2)
plot(c{1},out.p_glm_sig);
hold on, 
plot(c{1},out.p_surr_sig)
ylabel 'Proportion significant'
xlabel('Coherence');
legend({'GLM',sprintf('Perm test: %s',permtest)})
figure, 
plot(test_coherence,coh(mxi,:),'.')
hold on, plot([0 1],[0 1],'k');
xlabel 'target coherence'
ylabel 'observed coherence'
axis image