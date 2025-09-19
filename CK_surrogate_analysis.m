%% For varying coherence (only run this if you want to test/otherwise please go to next section and load saved results)
Fs = 500;          % Sampling frequency (Hz)
resamp = 50;

rng(123); %Fix the random seed

testsigs = {'orig','uncorr'}; % test signals
permtests = {'circshift_A','phaserand'}; %permutation types

nn = crossn([length(testsigs),length(permtests)]);
fig2 = figure;drawnow

fig = figure;drawnow
bw = .1;
for k = 1:size(nn,1)
    testsig = testsigs{nn(k,1)};
    permtest = permtests{nn(k,2)};

    % testsig = 'orig'; %Original belt signal
    %testsig = 'uncorr'; %Same spectrum  but decorrelated at the TFD timescale
    %testsig = 'sinewave';
    
    %permtest = 'circshift_A'; %Circular shift TF coefficients in time
    %permtest = 'circshift_X'; %Circular shift original signal
    
    % permtest = 'phaserand'; %Randomize phase of TF coefficients
    
    nperm = 2e3;
    
    test_coherence = .01:.005:.99;
    
    % test with actual belt signal
    load('testData.mat');
    x = resample(x(:),1,resamp);
    
    
    Fsrs = Fs./resamp;
    
    
    t = ((0:length(x) - 1) / Fsrs)';
    
    upsampFx = 3;
    
    switch permtest
         case 'circshift_A'
             upsampleTx = 1;
        otherwise
            upsampleTx = 0;
    end
    dbt_args = {bw,'lowpass',1,'upsampleFx',upsampFx,'bwtol',Inf,'upsampleTx',upsampleTx,'remodphase',true};
    
    
    dbx = dbt(x(:),Fsrs,dbt_args{:});
    %xuncorr = dbx.signal;
    
    [mx,mxi] = max(sum(abs(dbx.blrep).^2));
    
    f_br = dbx.frequency(mxi);
    dbxuncorr = dbt(x(:),Fsrs,bw,dbt_args{2:end},'upsampleTx',0,'upsampleFx',0,'shoulder',1);
    dbxuncorr.blrep = dbxuncorr.blrep.*exp(1i*2*pi*rand(size(dbxuncorr.blrep)));
    xuncorr = dbxuncorr.signal;
    switch testsig
        case'uncorr'
            x = xuncorr;
        case 'sinewave'
    
            %simulated data (if you want to test this then comment the load testdata portion )
            t = (0:length(x)-1)'/Fsrs;  % Time vector (10 minute duration)
            % Sine wave with a small amount of noise to avoid poorly defined
            % coherence at non-breathing frequencies
            x = sqrt(2*mx./length(t).*(upsampFx+1))*(sin(2*pi*f_br*t) + 1e-3*randn(size(t)));
            
    end
    dbx = dbt(x(:),Fsrs,dbt_args{:});
    [mx,mxi] = max(sum(abs(dbx.blrep).^2));
   
    %%% getbrate is unreliable for noisy signals, so will just use peak frequency in
    %%% the PSD
    % RespPeriod = getbrate(x,Fsrs);
    % f_br = 1./RespPeriod;
    
    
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
    %AX = AX-mean(AX);
    AY = dbY.blrep;
    %AY = AY-mean(AY); %Enforce zero mean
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
        case 'phaserand' %Randomize TF coefficient phase
            
            %Simply randomize the phase of coefficient values
            PHr = exp(1i*2*pi*rand([size(AX) 1 nperm]));
            AXsurr = AX.*PHr;
    end
    
    cohfun = @(x,y)squeeze(abs(sum(x.*conj(y)))./sqrt(sum(abs(x).^2).*sum(abs(y).^2)));
    coh = cohfun(AX,AY);
    %%% All of the surrogate coherence values
    cohsurr = cohfun(AXsurr,AY);
    
    pvsurr = mean(coh<=cohsurr,3);
    
    %%
    clear bb devs pvals
    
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
    fclose(fid);
    
    
    minp = 1./nperm;
    
    histdim = [50 1000];
    out = struct('coh',coh,'surrogate_pvals',pvsurr,'glmpval',pvals,'devs',devs,'freq',dbX.frequency,'coh_surrogate',cohsurr,'COM',COM);
    
    result.(testsig).(permtest) = out;

    [H,c] = hist3([coh(:),-log10(pvals(:)+minp)],histdim);
    Hn = H./sum(H,2);
    out.m_glm_pval = Hn*c{2}';
    out.p_glm_sig = Hn*(c{2}>-log10(.05))';
    
    [H2,c] = hist3([coh(:),-log10(pvsurr(:)+minp)],histdim);
    Hn2 = H2./sum(H2,2);
    out.m_surr_pval = Hn2*c{2}';
    out.p_surr_sig = Hn2*(c{2}>-log10(.05))';
    
    
   % save(fn,'-struct','out')
    figure(fig) 
    subplot(2,1,1)
    hold on
    if k==1
        pl(1,1)=plot(c{1},out.m_glm_pval);
    end
    hold on, 
    pl(1,k+1)=plot(c{1},out.m_surr_pval);
    ylabel 'Mean -log10(pval)'
    title(sprintf('Test comparison with %s signal and %s test',testsig,permtest))
    % title(sprintf('Test comparison with %s signal and %s test',testsig,regexprep(permtest,'_','\\_')))
%l    legend(pl,{'GLM',sprintf('Perm test: %s',permtest)})
    subplot(2,1,2)
    hold on
    if k == 1
        pl(2,1)=plot(c{1},out.p_glm_sig);
    end
    hold on, 
    pl(2,k+1)=plot(c{1},out.p_surr_sig);
    ylabel 'Proportion significant'
    xlabel('Coherence');
    lbl{k} =sprintf('testsig: %s\nPerm test: %s',testsig,permtest); 
    ylim([0 1.01])
%    legend(pl,{'GLM',sprintf('Perm test: %s',permtest)})
    figure(fig2)
    subplot(2,ceil(size(nn,1)/2),k)
    plot(test_coherence,coh(mxi,:),'.');
    hold on, plot([0 1],[0 1],'k');
    xlabel 'target coherence'
    ylabel 'observed coherence'
    axis image
    title(sprintf('Target vs measured coherence, %s signal and %s test',testsig,regexprep(permtest,'_','\\_')))
    drawnow
end
legend(pl(1,:),[{'GLM'},lbl]);
set(pl,'linewidth',2);
figure(fig)
