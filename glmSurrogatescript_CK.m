%% For varying coherence (only run this if you want to test/otherwise please go to next section and load saved results)
Fs = 500;          % Sampling frequency (Hz)

% simulated data (if you want to test this then comment the load testdata portion )
% t = 0:1/Fs:600-1/Fs;  % Time vector (10 minute duration)
% f_br = 0.3;             % Frequency of breathing)
% x = sin(2*pi*f_br*t);
%target_coherence = 0.55; % Desired coherence value (between 0 and 1)

% test with actual belt signal
load('testData.mat');
t = ((0:length(x) - 1) / Fs)';

 RespPeriod = getbrate(x,Fs);
 f_br = 1./RespPeriod;
dbx = dbt(x(:),Fs,.1,'shoulder',1);
dbx.blrep = dbx.blrep.*exp(1i*2*pi*rand(size(dbx.blrep)));
xuncorr = dbx.signal;
%x = cos(2*pi*t*f_br)+.01*randn(size(t));
% 
% dbx = dbt(x(:),Fs,.01,'lowpass',5);
% [mx,mxi] = max(median(abs(dbx.blrep)));
% f_br = dbx.frequency(mxi);
%Index of phase correlation over time
bw = .1;
upt=1;
dbx = dbt(x(:),Fs,bw,'lowpass',5,'bwtol',inf,'upsampleFx',0,'upsampleTx',upt,'shoulder',1);
clear PCT tscale
pad=5; %exclude this many edge samples
for k = 1:40*(upt+1)
    tscale(k) = (k-1)./dbx.sampling_rate;
    phph=dbx.blrep(pad+k:end-pad,:).*conj(dbx.blrep(pad+1:end-k-pad+1,:));
    bias = sqrt(sum(abs(phph).^2))./sum(abs(phph));
  
    PCT(:,k) = abs(mean(phph))./mean(abs(phph))-bias;
    
end
%PCT(PCT<0) = 0;
%PCT = PCT./sum(PCT,2);
%pdc_index = PCT*tscale'./sum(PCT,2);
[lse,expfit] = fitexp(tscale,PCT);
pdc_index = 1./lse(:,2) + 0./(zscore(lse(:,1))>-2);

% Test signal for which phase decorrelates at the scale of the observation


%mif = angle(sum(hhx,2)./sum(abs(hhx),2))./(2*pi)*Fs/10;

C_targets = 0.001:0.0003:0.99;
%C_targets = 0.001:0.01:0.99;
P_x = var(x); % Power of signal x (variance for zero-mean signals)
x = x(:);
NOISE_SCALE = 2500;

n = length(C_targets);
cohBrFreq = zeros(n,1);
Ppval_ParmFDR = zeros(n,1); Ppval_Parm = zeros(n,1);
Ppval_permFDR = zeros(n,1); Ppval_perm = zeros(n,1);
sig_snr = zeros(n,1);
PardF = zeros(n,1);

nPerm = 2000;
surrDist = zeros(n,nPerm);
%
if ~exist('glmresults2500.mat','file')

    rng(1);
    for j=1:n
        target_coherence = C_targets(j);                       
        if target_coherence == 0
            noise_power = NOISE_SCALE*P_x * 100; % Very high noise for near-zero coherence
        elseif target_coherence == 1
            noise_power = 0; % No noise for perfect coherence
        else
            noise_power = NOISE_SCALE*P_x * (1 - target_coherence^2) / (target_coherence^2);
        end
        %noise_power = 7000*noise_power;  % needs tuning of noise parameters to get the desired coherence (currently set to 1000)
        % Generate random noise with calculated power
        rndz = randn(size(t));
        rndz = rndz - mean(rndz);
        noise = sqrt(noise_power) * rndz;
        y = x + noise;  % LFP
        sig_snr(j) = 10*log10(P_x/var(noise));
    
        brCoh = dbtcohsurr(x,y,Fs,0.1,nPerm);
        cohBrFreq(j) =interp1(brCoh.dbtCoh.f,abs(brCoh.dbtCoh.coh),f_br,'nearest');
        BrFreq =interp1(brCoh.dbtCoh.f,brCoh.dbtCoh.f,f_br,'nearest');
        [brFreq_nearest,idxBrFreq] =intersect(brCoh.dbtCoh.f,BrFreq);
        Ppval_ParmFDR(j) = brCoh.dbtCoh.ParTest.pvalFDR(idxBrFreq);
        Ppval_Parm(j) = brCoh.dbtCoh.ParTest.pval(idxBrFreq);
        PardF(j) = brCoh.dbtCoh.ParTest.df(idxBrFreq);
        surrDist(j,:) = brCoh.dbtCoh.perMethod.surrdist(idxBrFreq,:);
        Ppval_permFDR(j) = brCoh.dbtCoh.perMethod.pvalsFDR(idxBrFreq);
        Ppval_perm(j) = brCoh.dbtCoh.perMethod.pvals(idxBrFreq);
        fprintf('%d ',j);
    end
    fprintf('\n');
    
    fprintf('Permutation Number %d \n',nPerm);
    % Print the results
    for j=1:n
        fprintf('Coherence: %0.3f,  GLM-FDR: %0.5f,  Surrogate-FDR: %0.5f\n',cohBrFreq(j),Ppval_ParmFDR(j), Ppval_permFDR(j));
    end
    % ===== Save results (only once)
    glmresults = struct();
    
    % Simulation/setup
    glmresults.Fs          = Fs;
    glmresults.x           = x;          % belt signal used
    glmresults.f_br        = f_br;
    glmresults.t           = t;
    glmresults.P_x         = P_x;
    glmresults.C_targets   = C_targets;
    glmresults.NOISE_SCALE = NOISE_SCALE;
    glmresults.nPerm       = nPerm;
    
    % Outputs you plotted/need
    glmresults.cohBrFreq       = cohBrFreq;
    glmresults.Ppval_ParmFDR   = Ppval_ParmFDR;
    glmresults.Ppval_Parm      = Ppval_Parm;
    glmresults.Ppval_permFDR   = Ppval_permFDR;
    glmresults.Ppval_perm      = Ppval_perm;
    glmresults.PardF           = PardF;
    glmresults.sig_snr         = sig_snr;
    glmresults.surrDist        = surrDist;
    
    % RNG state (handy for exact reproducibility)
    glmresults.rng_state = rng;
    
    % Write to disk (use -v7.3 in case arrays get big)
    save('glmresults2500.mat','glmresults','-v7.3');
    disp('Saved glmresults.mat');
    %%
%if exist('glmresults2500.mat','file')
else
    load('glmresults2500.mat','glmresults');
    % (optional) unpack to your original variable names:
    Fs = glmresults.Fs;
    x  = glmresults.x;
    f_br = glmresults.f_br;
    t  = glmresults.t;
    P_x = glmresults.P_x;
    C_targets   = glmresults.C_targets;
    NOISE_SCALE = glmresults.NOISE_SCALE;
    nPerm       = glmresults.nPerm;

    cohBrFreq       = glmresults.cohBrFreq;
    Ppval_ParmFDR   = glmresults.Ppval_ParmFDR;
    Ppval_Parm      = glmresults.Ppval_Parm;
    Ppval_permFDR   = glmresults.Ppval_permFDR;
    Ppval_perm      = glmresults.Ppval_perm;
    PardF           = glmresults.PardF;
    sig_snr         = glmresults.sig_snr;
    surrDist        = glmresults.surrDist;

    % If you want to restore RNG exactly:
    rng(glmresults.rng_state);
    disp('Loaded glmresults.mat — skipping simulation.');
% else
%     disp('No glmresults.mat found — run simulation then save.');
end
%%
% Choose the display target
Cdisp = 0.7;                    % or 0.5 for the alt example
rng(1);
z = randn(size(t)); z = z - mean(z);
noise_power = NOISE_SCALE * P_x * (1 - Cdisp^2) / (Cdisp^2);
noise = sqrt(noise_power) * z / std(z);   % variance-corrected draw
y_disp = x + noise;
SNRdB = 10*log10(var(x)/var(noise)); 
% (Optional) measure/annotate the actual coherence and p-values
br = dbtcohsurr(x, y_disp, Fs, 0.1, 500);                 % small nPerm is fine for caption
BrFreq = interp1(br.dbtCoh.f, br.dbtCoh.f, f_br, 'nearest');
[~, idxBr] = intersect(br.dbtCoh.f, BrFreq);
C_meas = abs(br.dbtCoh.coh(idxBr));
p_glm  = br.dbtCoh.ParTest.pvalFDR(idxBr);
p_surr = br.dbtCoh.perMethod.pvalsFDR(idxBr);

nPerm_fig = 2000;

% ---------- pick a 10 s window ----------
dur = 30; Nwin = round(dur*Fs); i0 = round(numel(t)/4);
idx = max(1,i0-floor(Nwin/2)) : min(numel(t), i0+ceil(Nwin/2)-1);
t_disp = (0:numel(idx)-1)/Fs;                      % 0, 1/Fs, ..., ~10 s
% ---------- figure ----------
f = figure('Position',[180 160 760 430]); 

% --- (A) time: z-scored traces so both are visible
subplot(2,1,1); hold on;
xz = (x - mean(x))/std(x); 
yz = (y_disp - mean(y_disp))/std(y_disp);
plot(t_disp, yz(idx), 'LineWidth',0.8,'Color',[0.6 0.6 0.6]);
plot(t_disp, xz(idx), 'LineWidth',1.2,'Color',[0.3 0.5 0.8]);
box off; grid on;
ylabel('Amplitude (z-score)');
legend('y = x + noise','x','Location','best','box','off');
title('30 s snippet of driver x and observation y');

% --- (B) PSD: dB scale, DBT band shaded, f_br line
[Px,Fx] = pwelch(x, 30*Fs, 15*Fs, 2^17, Fs);
[Py,Fy] = pwelch(y_disp, 30*Fs, 15*Fs, 2^17, Fs);
maskx = Fx<=1.2; masky = Fy<=1.2;
subplot(2,1,2); hold on;
plot(Fx(maskx), 10*log10(Px(maskx)+eps), 'LineWidth',1.2,'Color', [0.3 0.5 0.8]);
plot(Fy(masky), 10*log10(Py(masky)+eps), 'LineWidth',1.2,'Color',[0.6 0.6 0.6]);
xline(f_br,'k--','LineWidth',1.1);
xlabel('Frequency (Hz)'); ylabel('PSD (dB)');
xlim([0 1.2]); grid on; box off;
legend('x PSD','y PSD','Location','best','box','off');
title(sprintf('PSD (0–1.2 Hz), f=%.3f Hz', f_br));

% --- Compact super-title with true & measured coherence + SNR 
sgtitle(sprintf('C(true)=%.2f  |  C(meas)@f=%.3f  |  SNR=%.1f dB', Cdisp, C_meas, SNRdB));

%% 
% target vs measured coherence (amplitude)
figure('Position',[80 80 520 420]); hold on;
plot(C_targets, cohBrFreq, '.', 'MarkerSize',8,'Color',[0.5 0.5 0.5]);
plot([0 1],[0 1],'--','LineWidth',2.5,'Color',[0.8 0.1 0.2]);
xlabel('True coherence (amplitude)'); ylabel('Measured coherence (amplitude)');
title('True vs. measured coherence'); grid on; box off;
set(gca, 'FontSize', 14); box off;
% GLM vs Surrogate: significance vs coupling
thr = 0.05;
figure('Position',[620 80 560 420]); hold on;
plot(C_targets, -log10(Ppval_ParmFDR+ eps*exp(12)), '.', 'MarkerSize',9);
plot(C_targets, -log10(Ppval_permFDR+ eps), '.', 'MarkerSize',9);
yline(-log10(thr),'k--','LineWidth',2);
legend('GLM (FDR)','Surrogate (FDR)','Location','northwest','box','off');
xlabel('C_{target} (amplitude)'); ylabel('-log_{10} p'); grid on; box off;
title('Significance vs. coupling');
set(gca, 'FontSize', 14); box off;
%% -------- Agreement plot with permutation floor handling --------
CAP  = 4;                              % display cap: show up to -log10 p = 4 (1e-4)
pthr = 0.05;  thr = -log10(pthr);

p_floor_surr = 1/(nPerm + 1);          % surrogate resolution floor
yfloor = -log10(p_floor_surr);

% GLM p: clamp only for display so -log10(p) ≤ CAP (no arbitrary eps)
Pg = max(Ppval_ParmFDR(:), 10^(-CAP));
X  = -log10(Pg);                       % GLM axis (capped at CAP)

% Surrogate p: enforce permutation floor
Ps = max(Ppval_permFDR(:), p_floor_surr);
Y  = -log10(Ps);

% Optional tiny jitter to make the discrete surrogate stripes visible
%Y = Y + (rand(size(Y))-0.5)*0.0001;

figure('Position',[260 380 560 430]); hold on;
% Subtle shading for non-significant regions
patch([0 CAP CAP 0],[0 0 thr thr],[.4 .4 .4], ...
      'FaceAlpha',.08,'EdgeColor','none','HandleVisibility','off');  % y<thr
patch([0 thr thr 0],[0 CAP CAP 0],[.4 .4 .4], ...
      'FaceAlpha',.08,'EdgeColor','none','HandleVisibility','off');  % x<thr



scatter(X, Y, 10, cohBrFreq, 'filled'); colormap("cool");
cb = colorbar; cb.Label.String = 'Measured coherence';

% Axes, references, and floors
xlim([0 CAP]); ylim([0 CAP]);
plot([0 CAP],[0 CAP],'k--','LineWidth',1);           % 1:1 line
yline(yfloor,'k:','LineWidth',1.2);                  % surrogate floor
xline(thr,'k--','LineWidth',1);                      % GLM threshold p=0.05
yline(thr,'k--','LineWidth',1);                      % Surrogate threshold p=0.05

xlabel('-log10 p (GLM, FDR)');
ylabel('-log10 p (Surrogate, FDR)');
title('P-value agreement'); grid on; box off;

text(CAP-0.1*CAP, 0.25, sprintf('GLM points at axis cap indicate p < 10^{-%d}', CAP), ...
     'HorizontalAlignment','right','FontSize',9,'Color',[.2 .2 .2]);

% (Optional label for the floor)
text(0.02*CAP, yfloor+0.08, ...
     sprintf('surrogate floor = 1/(%d+1) = %.4f', nPerm, p_floor_surr), ...
     'FontSize',10,'Color',[0.2 0.2 0.2]);
xlim([0 4.1]);
%% choose bin width by target samples/bin
target_per_bin = 70;
dx = C_targets(2) - C_targets(1);      % 0.0005
bw = target_per_bin * dx;              % ≈ 0.02 amplitude
edges = 0:bw:1;
[~,~,bin] = histcounts(C_targets, edges);
bin = bin(:); idx = bin > 0;
% counts per bin (to sanity-check)
Nbin = accumarray(bin(idx), 1, [numel(edges)-1,1], @sum, NaN);
det_glm  = accumarray(bin(idx),  (Ppval_ParmFDR(idx)  < 0.05), [numel(edges)-1,1], @mean, NaN);
det_perm = accumarray(bin(idx),  (Ppval_permFDR(idx) < 0.05), [numel(edges)-1,1], @mean, NaN);
cent = (edges(1:end-1)+edges(2:end))/2;
figure('Position',[220 320 560 420]); hold on;
plot(cent, det_perm, '-s','LineWidth',1.4,'MarkerSize',4);
plot(cent, det_glm,  '-o','LineWidth',1.4,'MarkerSize',4);
xlabel('True coherence (amplitude)'); ylabel('Detection rate (FDR<0.05)');
legend('Surrogates','GLM','Location','southeast','box','off'); 
title(sprintf('Power vs. coupling'));
set(gca, 'FontSize', 14); box off; grid on; 

%
YMAX = 4;                       % show up to 10^-4; adjust if you want
pthr = 0.05;
p_floor_surr = 1/(nPerm + 1);   % here nPerm=2000 -> 5.0e-4

% Prepare values for plotting
p_glm_plot  = Ppval_ParmFDR; 
p_glm_plot(p_glm_plot <= 0) = 10^(-YMAX);          % clip zeros to axis cap
y_glm  = min(-log10(p_glm_plot), YMAX);            % saturate at YMAX

p_surr_plot = max(Ppval_permFDR, p_floor_surr);    % respect surrogate floor
y_surr = -log10(p_surr_plot);

figure('Position',[160 80 560 420]); hold on;
plot(sig_snr, y_surr, '.', 'MarkerSize', 8);       % Surrogate (FDR)
plot(sig_snr, y_glm,  '.', 'MarkerSize', 8);       % GLM (FDR)


% Reference lines
yline(-log10(pthr),'k--','LineWidth',2);                           % p=0.05
yline(-log10(p_floor_surr),'k:','LineWidth',1);                    % surrogate floor
text(min(xlim)+2, -log10(p_floor_surr)+0.05, 'surrogate floor', ...
     'FontSize',10,'Color',[0.2 0.2 0.2]);

ylim([0 YMAX]); grid on; box off;
legend('Surrogate (FDR)','GLM (FDR)','Location','northwest','box','off');
xlabel('SNR (dB)'); ylabel('-log10 p');
title('Significance vs. SNR');
set(gca, 'FontSize', 14);

%% Surrogate histogram snapshots (low / mid / high coupling)
idx_low = find(C_targets>=0.18,1,'first');
idx_mid = find(C_targets>=0.4521,1,'first');
idx_hi  = find(C_targets>=0.85,1,'first');
for k = [idx_low idx_mid idx_hi]
    figure('Position',[260 420 600 340]); hold on;
    histogram(surrDist(k,:), 150, 'Normalization','probability','EdgeColor','none');
    xline(cohBrFreq(k),'r-','LineWidth',1.5);
    xlabel('Coherence amplitude'); ylabel('Probability'); xlim([0 1]); box off;
    title(sprintf('True Coherence=%.2f | p(GLM)=%.5f | p(surr)=%.4f', ...
        C_targets(k), Ppval_ParmFDR(k), Ppval_permFDR(k)));
    set(gca, 'FontSize', 14); box off;
end

%% ============================  Threshold summaries  ========================
% C50 / C80 / C90 thresholds from binned power curves
i50g = find(det_glm  >= 0.5, 1, 'first');  C50_glm  = cent(i50g);
i50s = find(det_perm >= 0.5, 1, 'first');  C50_perm = cent(i50s);

i80g = find(det_glm  >= 0.8, 1, 'first');  C80_glm  = cent(i80g);
i80s = find(det_perm >= 0.8, 1, 'first');  C80_perm = cent(i80s);

i90g = find(det_glm  >= 0.9, 1, 'first');  C90_glm  = cent(i90g);
i90s = find(det_perm >= 0.9, 1, 'first');  C90_perm = cent(i90s);

fprintf('C50: GLM=%.2f, Surrogate=%.2f | C80: GLM=%.2f, Surrogate=%.2f | C90: GLM=%.2f, Surrogate=%.2f\n', ...
    C50_glm, C50_perm, C80_glm, C80_perm, C90_glm, C90_perm);

% Empirical SNR at 80% power bins (from your sig_snr)
snr80_glm  = mean(sig_snr(bin==i80g), 'omitnan');
snr80_perm = mean(sig_snr(bin==i80s), 'omitnan');
fprintf('SNR@80%%: GLM=%.1f dB, Surrogate=%.1f dB (Δ=%.1f dB)\n', ...
    snr80_glm, snr80_perm, snr80_perm - snr80_glm);


%% Plot example distributions
color1 = [0 0 0.1];
redDotSize = 70;
binNum = 200;

numSites = length(cohBrFreq);
i=1;
%for i = 1:numSites
    figure('Position', [100 200 650 450]);
    hold on;
    % Plot histogram
    histogram(surrDist(i,:), binNum, 'FaceColor', color1, ...
        'Normalization', 'probability', 'EdgeColor', 'none');

    % Plot observed coherence
    scatter(cohBrFreq(i), 0, redDotSize, 'filled', ...
        'MarkerFaceColor', [0.95, 0.2, 0.4]);

    % Labels and formatting
    xlabel('Coherence'); ylabel('Probability');
    title(sprintf('Surrogate Distribution - Site %d', i));
    legend({'Surrogate distribution', 'Observed coherence'}, ...
        'Location', 'northeast', 'Box', 'off');
    set(gcf, 'color', 'w'); xlim([0 1]);
    set(gca, 'FontSize', 12); box off;

    % Add p-values
    yl = ylim;
    text(0.05, 0.9*yl(2), sprintf('Surrogate-based p (FDR-corrected) = %.4f', Ppval_permFDR(i)), 'FontSize', 12);
    text(0.05, 0.8*yl(2), sprintf('GLM p (FDR-corrected) = %.4f', Ppval_ParmFDR(i)), 'FontSize', 12);
%end


% Plot the signals (optional)
figure;
subplot(2,1,1);
plot(t, x);
title('Signal x');
xlabel('Time (s)');
ylabel('Amplitude');


subplot(2,1,2);
plot(t, y);
title('Signal y (with noise)');
xlabel('Time (s)');
ylabel('Amplitude');

% Plot the coherence (optional)
figure('Position',[600,400,450,350]);
plot(brCoh.dbtCoh.f,abs(brCoh.dbtCoh.coh),'LineWidth',1.5,'color',color1)
xlim([0 max(brCoh.dbtCoh.f)])
ylim([0 1]);
pidx = find(brCoh.dbtCoh.ParTest.pvalFDR < 0.05);
ylabel('Coherence')
xlabel('Frequency (Hz)')
set(gca, "FontSize",15,'ytick',[0:0.1:1],'YTickLabel',{0,[],[],[],[],0.5,[],[],[],[],1})
line([f_br f_br],[0 0.86],'color',[0.9,0.4,0.1],LineStyle ='--', LineWidth = 1.9)
%aa=vline(brRate,'r');
% aa.LineStyle ='--';
% aa.LineWidth = 2;
box off; grid off;