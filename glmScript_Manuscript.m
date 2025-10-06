%% GLM vs Surrogate (circshift & phaserand) — Power & -log10(p) Curves
% Requires: DBT toolbox on path (dbt.m, complexglm.m), testData.mat with x
% Output:   Figure with two panels + printed C50/C80 summary + example figure

clear; clc; rng(123);

addpath('DBT')

%% ---------- Params ----------
Fs          = 500;                      % original Fs (Hz)
resamp      = 2;                       % downsample factor (integer)
Fsrs        = Fs / resamp;              % resampled Fs
bw          = 0.2;                      % DBT bandwidth (Hz)
upsampFx    = 3;                        % DBT freq upsampling (integer)
useSignal   = 'orig';                 % {'orig','uncorr'}
nPerm       = 2000;                     % surrogate count
cohGrid     = 0.0001:0.0001:0.9999;         % target coherence sweep
alphaThr    = 0.05;                     % significance level
plotRangeHz = [0 1.2];                  % display band for example plots
pFloor      = 1/(nPerm+1);              % surrogate resolution floor (for display)
color_cir = [0, 0.4470, 0.7410];
color_phr = [0.4660, 0.6740, 0.1880];
color_glm = [0.8500, 0.3250, 0.0980];
%% ---------- Load driver x and prep ----------
load('testData.mat','x');               % expects variable x
x   = resample(x(:), 1, resamp);
t   = ((0:numel(x)-1) / Fsrs).';
dbt_args = {bw,'lowpass',1,'upsampleFx',upsampFx,'bwtol',Inf,'upsampleTx',0,'remodphase',true};

% Peak breathing frequency from DBT of x
dbx  = dbt(x, Fsrs, dbt_args{:});
powT = sum(abs(dbx.blrep).^2, 1);       % 1 x F x (R=1)
[~, mxi] = max(powT(:));
mxi = mxi(1);
f_br = dbx.frequency(mxi);

% "uncorr" version (same spectrum, decorrelated at TFD scale)
dbx_unc        = dbt(x, Fsrs, bw, dbt_args{2:end}, 'upsampleTx', 0, 'upsampleFx', 0, 'shoulder', 1);
dbx_unc.blrep  = dbx_unc.blrep .* exp(1i*2*pi*rand(size(dbx_unc.blrep)));
x_uncorr       = dbx_unc.signal;

switch lower(useSignal)
    case 'orig',   x_use = x;
    case 'uncorr', x_use = x_uncorr;
    otherwise,     error('useSignal must be ''orig'' or ''uncorr''.');
end

% DBT of final driver
dbX  = dbt(x_use, Fsrs, dbt_args{:});
AX   = dbX.blrep;                        % T x F x 1
powT = sum(abs(AX).^2, 1);
[~, mxi] = max(powT(:)); mxi = mxi(1);
f_br = dbX.frequency(mxi);

%% ---------- Set noise SD so coherence peaks at cohGrid ----------
% Classical coherence mapping, using driver power at the breathing bin.
mx       = powT(mxi);                    % peak power (time-avg at f_br)
noiseSD  = sqrt((1./cohGrid.^2 - 1) .* mx .* Fsrs/2 ./ bw .* (upsampFx+1) ./ length(x_use));

% Generate Y for all targets: y = x + noise, then DBT
Y   = x_use + randn(numel(x_use), numel(cohGrid)) .* noiseSD;   % N x Ncoh
dbY = dbt(Y, Fsrs, dbt_args{:});
AY  = dbY.blrep;                        % T x F x Ncoh

%% ---------- Stats ----------
% Classical coherence per frequency & target (F x Ncoh)
cohfun = @(X,Y) squeeze( ...
    abs(sum(X .* conj(Y), 1)) ./ ...
    max(sqrt(sum(abs(X).^2, 1) .* sum(abs(Y).^2, 1)), eps) ...
    );
coh_obs = cohfun(AX, AY);

% GLM p-values at every frequency and target
[F, Ncoh] = deal(numel(dbX.frequency), size(AY,3));
p_glm = nan(F, Ncoh);
for ci = 1:Ncoh
    blx = AX(:,:,1);                   % T x F
    bly = AY(:,:,ci);                  % T x F
    [~, dv, ~] = complexglm(bly, blx, 'diagonly', true, 'intercept', false);
    p_glm(:,ci) = 1 - chi2cdf(dv(:), 2);   % complex LRT ~ chi2(2)
end

% Surrogates on AX only (preserve AY)
T = size(AX,1);

% ---- circular shift of AX in time (build all shifts in one 4D array) ----
D = zeros(T,1,1,nPerm, 'like', AX);
rshifts = randi([0, T-1], nPerm, 1);
for p = 1:nPerm, D(rshifts(p)+1,1,1,p) = 1; end
AXs_circ = ifft( fft(AX,[],1) .* fft(D,[],1), [], 1 );   % T x F x 1 x nPerm

% ---- phase randomization of AX ----
AXs_phase = AX .* exp(1i*2*pi*rand([size(AX) 1 nPerm]));

% Coherence under surrogates: F x nPerm x Ncoh
coh_surr_circ  = nan(F, nPerm, Ncoh);
coh_surr_phase = nan(F, nPerm, Ncoh);
% for p = 1:nPerm
%     coh_surr_circ(:, p, :)  = cohfun(AXs_circ(:,:,:,p),  AY);
%     coh_surr_phase(:, p, :) = cohfun(AXs_phase(:,:,:,p), AY);
% end
fprintf('Computing surrogate data for frequency %i,0');
fpn = 0;
for p = 1:length(dbY.frequency)
    fpn = fprintf([repmat('\b',1,fpn),'%i'],p)-fpn;
    coh_surr_circ( p,:, :)  = cohfun(AXs_circ(:,p,:,:),  AY(:,p,:)).';
    coh_surr_phase( p, :,:) = cohfun(AXs_phase(:,p,:,:), AY(:,p,:)).';
end

% p-values from surrogate tails (broadcast observed F x 1 x Ncoh)
coh_obs_exp = reshape(coh_obs, [F 1 Ncoh]);
p_circ      = squeeze(mean(coh_obs_exp <= coh_surr_circ,  2));   % F x Ncoh
p_phase     = squeeze(mean(coh_obs_exp <= coh_surr_phase, 2));   % F x Ncoh


%% ---------- Plot 1: Example figure (time, PSD, |C(f)|) ----------
% Pick an example target coherence from the sweep
Cdisp = 0.6;
[~, iC]  = min(abs(cohGrid - Cdisp));
y_disp   = Y(:, iC);                      % observation at Cdisp
x_disp   = x_use;                         % driver used in sweep
t_full   = ((0:numel(x_disp)-1)/Fsrs).';

% Window (30 s) for time panel
dur   = 20; Nwin = round(dur*Fsrs); i0 = round(numel(t_full)/4);
idxW  = max(1, i0-floor(Nwin/2)) : min(numel(t_full), i0+ceil(Nwin/2)-1);
t_disp = (0:numel(idxW)-1)/Fsrs;

% Coherence spectrum for the example pair
coh_example = cohfun(AX, AY(:,:,iC));     % F x 1
C_meas      = coh_example(mxi);
SNRdB       = 10*log10(var(x_disp)/var(y_disp - x_disp));

figure('Position',[180 160 760 430]);

% (A) Time traces (z-scored)
subplot(3,1,1); hold on;
xz = (x_disp - mean(x_disp))/std(x_disp);
yz = (y_disp - mean(y_disp))/std(y_disp);
plot(t_disp, yz(idxW), 'LineWidth',0.8,'Color',[0.6 0.6 0.6]);
plot(t_disp, xz(idxW), 'LineWidth',1.2,'Color',[0.3 0.5 0.8]);
box off; grid on; ylabel('Amplitude (z-score)');
legend('y = x + noise','x','Location','best','box','off');
title(sprintf('%ds snippet of driver x and observation y',dur));

% (B) PSD (0–1.2 Hz)
[Px,Fx] = pwelch(x_disp, 30*Fsrs, 15*Fsrs, 2^17, Fsrs);
[Py,Fy] = pwelch(y_disp, 30*Fsrs, 15*Fsrs, 2^17, Fsrs);
maskx = Fx<=plotRangeHz(2); masky = Fy<=plotRangeHz(2);
subplot(3,1,2); hold on;
plot(Fx(maskx), 10*log10(Px(maskx)+eps), 'LineWidth',1.2,'Color',[0.3 0.5 0.8]);
plot(Fy(masky), 10*log10(Py(masky)+eps), 'LineWidth',1.2,'Color',[0.6 0.6 0.6]);
xline(f_br,'k--','LineWidth',1.1);
xlabel('Frequency (Hz)'); ylabel('PSD (dB)');
xlim(plotRangeHz); grid on; box off;
legend('X(f)','Y(f)','Location','best','box','off');
title(sprintf('PSD (0–1.2 Hz), f=%.3f Hz', f_br));

% (C) |C(f)| across band
subplot(3,1,3); hold on;
plot(dbX.frequency, coh_example, 'LineWidth',1.5, 'Color',[0.9 0.2 0.1]);
xline(f_br,'k--','LineWidth',1.1);
xlabel('Frequency (Hz)'); ylabel('Coherence amplitude');
xlim(plotRangeHz); ylim([0 1]); grid on; box off;
title(sprintf('|C(f)| — C(true)=%.2f, C(meas)@f=%.3f, SNR=%.1f dB', Cdisp, C_meas, SNRdB));

sgtitle('Example: x, y = x + noise, and |C(f)|');


% ---------- Plot 2: True vs measured coherence
C_targets  = cohGrid;                 % 1 x Ncoh
cohBrFreq  = coh_obs(mxi, :);         % measured coherence at breathing bin across targets
% --- (1) Target vs measured coherence (amplitude)
figure('Position',[80 80 520 420]); hold on;
plot(C_targets, cohBrFreq, '.', 'MarkerSize',4,'Color',[0.3 0.5 0.7]);
plot([0 1],[0 1],'--','LineWidth',2.5,'Color',[0.8 0.1 0.2]);
xlabel('True coherence (amplitude)'); ylabel('Measured coherence (amplitude)');
title('True vs. measured coherence'); grid on; box off; set(gca,'FontSize',14);


%% ====================== hist3-style mean(-log10 p) & proportion sig ======================
% Inputs expected:
%   coh_obs : F x Ncoh        % measured coherence amplitude per freq & target
%   p_glm   : F x Ncoh        % RAW p (GLM)
%   p_circ  : F x Ncoh        % RAW p (circshift surrogate)
%   p_phase : F x Ncoh        % RAW p (phaserand surrogate)
%   nPerm, alphaThr, dbX.frequency, f_br

thrlog = -log10(alphaThr);
useFDR = false;
% ---- Choose ONE mode ----
MODE = 'breathing';    % 'pooled' (all freqs, very smooth) or 'breathing' (just f_br row)

if useFDR
    [F, Ncoh] = size(p_glm);
    q_glm   = nan(F, Ncoh);
    q_circ  = nan(F, Ncoh);
    q_phase = nan(F, Ncoh);

    for ci = 1:Ncoh
        q_glm(:,ci)   = fdr_bh_adjust_col(p_glm(:,ci));    % FDR over freqs for this target
        q_circ(:,ci)  = fdr_bh_adjust_col(p_circ(:,ci));
        q_phase(:,ci) = fdr_bh_adjust_col(p_phase(:,ci));
    end
    pval_Parm   = q_glm;
    pval_circ   = q_circ;
    pval_phase  = q_phase;
else
    pval_Parm   = p_glm;
    pval_circ   = p_circ;
    pval_phase  = p_phase;
end

switch MODE
    case 'pooled'
        coh   = coh_obs(:);
        pG    = pval_Parm(:);
        pC    = pval_circ(:);
        pP    = pval_phase(:);
    case 'breathing'
        [~, iBr] = min(abs(dbX.frequency(:) - f_br)); iBr = iBr(1);
        coh   = coh_obs(iBr,:).';       % vector Ncoh x 1
        pG    = pval_Parm(iBr,:).';
        pC    = pval_circ(iBr,:).';
        pP    = pval_phase(iBr,:).';
    otherwise
        error('MODE must be ''pooled'' or ''breathing''.');
end

% ---- Floors for display stability (no additive bias) ----
CAP_raw      = 4;                 % show up to 10^-5 for GLM
p_floor_glm  = 10^(-CAP_raw);     % GLM display floor
p_floor_surr = 1/(nPerm + 1);     % natural surrogate floor

logpG = -log10(max(pG, p_floor_glm));
logpC = -log10(max(pC, p_floor_surr));
logpP = -log10(max(pP, p_floor_surr));


% ---- Common bin centers for ALL curves (so lines share x) ----
nC = 50;      % coherence bins
nP = 1000;    % logp bins
cohCtrs  = linspace(0, 1, nC);                % C-axis centers
logpMax  = max([logpG; logpC; logpP]);        % auto scale the y-bins
logpCtrs = linspace(0, max(logpMax, thrlog*1.1), nP);

% ---- Helper to produce mean(-log10 p) and proportion significant by coh bin
compute_curves = @(cohVals, logpVals) ...
    local_hist3_curves(cohVals, logpVals, cohCtrs, logpCtrs, thrlog);

[m_glm,  pS_glm]  = compute_curves(coh, logpG);
[m_circ, pS_circ] = compute_curves(coh, logpC);
[m_phase,pS_phase]= compute_curves(coh, logpP);

% ---- Plot
fig = figure('Position',[200 160 720 600]);

subplot(2,1,1); hold on;
plot(cohCtrs, m_glm,  'LineWidth',1.8);
plot(cohCtrs, m_circ, 'LineWidth',1.8);
plot(cohCtrs, m_phase,'--','LineWidth',1.8);
yline(thrlog,'k:','LineWidth',1.2,'HandleVisibility','off');
ylabel('Mean -log_{10}(p)');
title(sprintf('hist3-style (%s)', MODE));
legend({'GLM','Circ. shift','Phase rand'}, 'Location','southeast','box','off');
grid on; box off; xlim([0 1]);

subplot(2,1,2); hold on;
plot(cohCtrs, pS_glm,  'LineWidth',1.8);
plot(cohCtrs, pS_circ, 'LineWidth',1.8);
plot(cohCtrs, pS_phase,'--','LineWidth',1.8);
xlabel('Coherence'); ylabel('Proportion significant');
legend({'GLM','Circ. shift','Phase rand'}, 'Location','southeast','box','off');
grid on; box off; xlim([0 1]);

%% --- (4) Power vs coupling, binned
target_per_bin = 250;
dx = C_targets(2) - C_targets(1);
bw_bin = target_per_bin * dx; edges = C_targets(1):bw_bin:C_targets(end); cent = (edges(1:end-1)+edges(2:end))/2;
[~,~,bin] = histcounts(coh', edges); idx = bin>0;

det_glm    = accumarray(bin(idx).', double(pG(idx)  < 0.05).', [numel(edges)-1,1], @mean, NaN);
det_circ   = accumarray(bin(idx).', double(pC(idx)  < 0.05).', [numel(edges)-1,1], @mean, NaN);
det_phase  = accumarray(bin(idx).', double(pP(idx) < 0.05).', [numel(edges)-1,1], @mean, NaN);

figure('Position',[220 320 560 420]); 
%subplot(133)
plot(cent, det_circ,  '-s','LineWidth', 2,'MarkerSize',4,'Color',color_cir); hold on;
plot(cent, det_phase, '-d','LineWidth', 2,'MarkerSize',4,'Color',color_phr);
plot(cent, det_glm,   '-o','LineWidth', 2,'MarkerSize',4,'Color',color_glm);
hold off;
xlabel('Observed coherence (amplitude)'); ylabel('Detection rate');
legend('Circ. shift','Phase rand','GLM','Location','southeast','box','off','Orientation','horizontal');
title('Power vs. coupling'); set(gca,'FontSize',14); grid on; box off;

% --- (5) Significance vs SNR, FDR versions
% SNR per target from the actual noise realizations
noise_all = Y - repmat(x_use, 1, size(Y,2));
sig_snr   = arrayfun(@(i) 10*log10(var(x_use)/var(noise_all(:,i))), 1:numel(C_targets));

% ============================ Threshold summaries ============================
% ----- C50 / C80 / C90 from binned power curves (simple style) -----
i50g = find(det_glm   >= 0.5, 1, 'first');  C50_glm   = cent(i50g);
i50c = find(det_circ  >= 0.5, 1, 'first');  C50_circ  = cent(i50c);
i50p = find(det_phase >= 0.5, 1, 'first');  C50_phase = cent(i50p);

i80g = find(det_glm   >= 0.8, 1, 'first');  C80_glm   = cent(i80g);
i80c = find(det_circ  >= 0.8, 1, 'first');  C80_circ  = cent(i80c);
i80p = find(det_phase >= 0.8, 1, 'first');  C80_phase = cent(i80p);

i90g = find(det_glm   >= 0.9, 1, 'first');  C90_glm   = cent(i90g);
i90c = find(det_circ  >= 0.9, 1, 'first');  C90_circ  = cent(i90c);
i90p = find(det_phase >= 0.9, 1, 'first');  C90_phase = cent(i90p);

fprintf('C50: GLM=%.2f, Circ=%.2f, Phase=%.2f | ', C50_glm, C50_circ, C50_phase);
fprintf('C80: GLM=%.2f, Circ=%.2f, Phase=%.2f | ', C80_glm, C80_circ, C80_phase);
fprintf('C90: GLM=%.2f, Circ=%.2f, Phase=%.2f\n',  C90_glm, C90_circ, C90_phase);

% ----- Empirical SNR at 80%% power bins -----
snr80_glm   = mean(sig_snr(bin==i80g), 'omitnan');
snr80_circ  = mean(sig_snr(bin==i80c), 'omitnan');
snr80_phase = mean(sig_snr(bin==i80p), 'omitnan');

fprintf('SNR@80%%: GLM=%.1f dB, Circ=%.1f dB, Phase=%.1f dB | ', ...
    snr80_glm, snr80_circ, snr80_phase);
fprintf('Δ(Circ–GLM)=%.1f dB, Δ(Phase–GLM)=%.1f dB\n', ...
    snr80_circ - snr80_glm, snr80_phase - snr80_glm);

%% ============================ p-values agreement  ============================
thrlog = -log10(alphaThr);


[~, iBr] = min(abs(dbX.frequency(:) - f_br)); iBr = iBr(1);
coh   = coh_obs(iBr,:).';       % vector Ncoh x 1
pG    = p_glm(iBr,:).';
pC    = p_circ(iBr,:).';
pP    = p_phase(iBr,:).';

% ---- Floors for display stability (no additive bias) ----

%p_floor_glm  = 10^(-CAP);     % GLM display floor
p_floor_glm  = p_floor_surr;        % match GLM display floor to surrogate floor
p_floor_surr = 1/(nPerm + 1);     % natural surrogate floor
yfloor = -log10(p_floor_surr);

logpG = -log10(max(pG, p_floor_glm));
logpC = -log10(max(pC, p_floor_surr));
logpP = -log10(max(pP, p_floor_surr));

CAP  = -log10(p_floor_surr);
figure('Position',[260 380 560 430]); hold on;

% Shade non-significant regions (note: use thrlog, not alphaThr)
patch([0 CAP CAP 0], [0 0 thrlog thrlog], [.4 .4 .4], ...
    'FaceAlpha',.08,'EdgeColor','none','HandleVisibility','off');  % y < thr
patch([0 thrlog thrlog 0], [0 CAP CAP 0], [.4 .4 .4], ...
    'FaceAlpha',.08,'EdgeColor','none','HandleVisibility','off');  % x < thr


rng(7);                          % fixed seed for reproducibility
jitMag = 0.05;                  % jitter size in log10-units (tweak 0.01–0.03)
maskG = (logpG >= CAP - 5*eps);   % points hitting the cap
maskP = (logpP >= CAP - 5*eps);
% add small symmetric jitter, then clip back into axes range
logpG(maskG) = min(max(logpG(maskG) + (rand(sum(maskG),1)-0.5)*2*jitMag, 0), CAP);
logpP(maskP) = min(max(logpP(maskP) + (rand(sum(maskP),1)-0.5)*2*jitMag, 0), CAP);

scatter(logpG, logpP, 10, cohBrFreq, 'filled'); 
colormap(viridis_map(256));
cb = colorbar;
clim([0 1]); 
cb.Ticks = 0:0.25:1;
cb.Label.String = 'Measured coherence';

xlim([0 CAP]); ylim([0 CAP]);
plot([0 CAP],[0 CAP],'k--','LineWidth',1);      % 1:1 line
%yline(yfloor,'k:','LineWidth',1.2);             % permutation floor
xline(thrlog,'k--','LineWidth',1);              % GLM p=0.05
yline(thrlog,'k--','LineWidth',1);              % Phase p=0.05

xlabel('-log_{10} p (GLM)'); ylabel('-log_{10} p (Phase rand)');
title('P-value agreement (GLM vs Phase randomization)');
grid on; box off;

text(CAP*0.98, 0.25, sprintf('Axis cap = permutation floor = 1/(%d+1)', nPerm), ...
    'HorizontalAlignment','right','FontSize',9,'Color',[.2 .2 .2]);

%% =================== ROC: positives @ f_br, negatives @ control Hz ===================
% ------------ Settings ------------
negHz     = 1;            % single control (non-breathing) frequency
exclWidth = max(2*bw, 0.04);% safety window around f_br
markAlpha = true;           % mark operating point
alphaThr  = 0.05;

% ------------ Positive/negative frequency bins ------------
f = dbX.frequency(:);
[~, iPos] = min(abs(f - f_br));    % positive (breathing) bin index

% single negative bin (0.8 Hz), skip if too close to f_br
if abs(negHz - f_br) < exclWidth
    error('negHz (%.3f Hz) too close to f_br (%.3f Hz). Pick a different control.', negHz, f_br);
end
[~, iNeg] = min(abs(f - negHz));   % single negative/control bin

% ------------ Prepare p-values (floor + optional FDR) ------------

% floor to avoid log10(0) -> Inf
minp = 1e-12;
if exist('nPerm','var') && ~isempty(nPerm), minp = 1/(nPerm+1); end
qq_glm   = max(pval_Parm,   minp);
qq_circ  = max(pval_circ,  minp);
qq_phase = max(pval_phase, minp);

% ------------ Scores (higher = more positive evidence) ------------
score_glm_pos   = -log10(qq_glm(iPos,:));   % 1×Ncoh (positives)
score_circ_pos  = -log10(qq_circ(iPos,:));
score_phase_pos = -log10(qq_phase(iPos,:));

score_glm_neg   = -log10(qq_glm(iNeg,:));   % 1×Ncoh (single negative freq across targets)
score_circ_neg  = -log10(qq_circ(iNeg,:));
score_phase_neg = -log10(qq_phase(iNeg,:));

% ------------ Assemble (positives then negatives) ------------
S_glm   = [score_glm_pos(:);   score_glm_neg(:)];
S_circ  = [score_circ_pos(:);  score_circ_neg(:)];
S_phase = [score_phase_pos(:); score_phase_neg(:)];

Z = [true(Ncoh,1); false(Ncoh,1)];   % labels: 1=positive (breathing bin), 0=negative (control 0.8 Hz)

% filter NaN/Inf consistently
valid_g = isfinite(S_glm);
valid_c = isfinite(S_circ);
valid_p = isfinite(S_phase);

% ------------ ROC + AUC ------------
[tpr_g,fpr_g,auc_g] = local_roc(S_glm(valid_g),   Z(valid_g));
[tpr_c,fpr_c,auc_c] = local_roc(S_circ(valid_c),  Z(valid_c));
[tpr_p,fpr_p,auc_p] = local_roc(S_phase(valid_p), Z(valid_p));

% ------------ Plot ------------
figure('Position',[220 220 560 500]); hold on;
plot(fpr_c, tpr_c, '-', 'LineWidth',2.0, 'Color', color_cir);   % circ
plot(fpr_p, tpr_p, '-', 'LineWidth',2.0, 'Color', color_phr);   % phase
plot(fpr_g, tpr_g, '-', 'LineWidth',2.0, 'Color', color_glm);   % GLM
plot([0 1],[0 1],'k:','HandleVisibility','off');

xlabel('False positive rate (controls @ 1 Hz)');
ylabel('True positive rate (breathing bin)');
title(sprintf('ROC (neg @ %.2f Hz); AUC: Circ=%.3f, Phase=%.3f, GLM=%.3f', ...
    negHz, auc_c, auc_p, auc_g));
legend({'Circ. shift','Phase rand','GLM'}, 'Location','southeast','box','off');
axis square; xlim([0 1]); ylim([0 1]); grid on; box off;


% ------------ Confusion logic at a fixed α (reference) ------------
% Positives (iPos): p <= α -> TP;  p > α -> FN
% Negatives (iNeg): p <= α -> FP;  p > α -> TN

% (Optional) show where q = 0.05 lands on each curve
qthr = -log10(alphaThr);
[tp,fp] = deal(nan(3,1));
[tp(1),fp(1)] = local_point_at_threshold(S_glm,  Z, qthr);
[tp(2),fp(2)] = local_point_at_threshold(S_circ, Z, qthr);
[tp(3),fp(3)] = local_point_at_threshold(S_phase,Z, qthr);
plot(fp, tp, 'ko', 'MarkerFaceColor','k', 'MarkerSize',4, 'HandleVisibility','off');

%% --- (6) Surrogate histogram snapshots (using circshift by default)

surrDist = squeeze(coh_surr_phase(mxi, :, :)).';   % coh_surr_phase or   coh_surr_circ
idx_low = find(C_targets>=0.18,   1, 'first');
idx_mid = find(C_targets>=0.4521, 1, 'first');
idx_hi  = find(C_targets>=0.85,   1, 'first');
for k = [idx_low idx_mid idx_hi]
    figure('Position',[260 420 700 300]); hold on;
    histogram(surrDist(k,:), 200, 'Normalization','probability','EdgeColor','none');
    xline(cohBrFreq(k),'r-','LineWidth',1.5);
    xlabel('Coherence amplitude'); ylabel('Probability'); xlim([0 1]); box off;
    title(sprintf('True C=%.2f | q(GLM)=%.5f | q(surr)=%.4f', ...
        C_targets(k), pG(k), pP(k)));
    set(gca,'FontSize',14); box off;
end

% --- (7) Threshold summaries (binned C50/C80/C90 from FDR curves)
i50g = find(det_glm  >= 0.5, 1, 'first');  C50_glm  = cent(i50g);
i50c = find(det_circ >= 0.5, 1, 'first');  C50_circ = cent(i50c);
i50p = find(det_phase>= 0.5, 1, 'first');  C50_phase = cent(i50p);

i80g = find(det_glm  >= 0.8, 1, 'first');  C80_glm  = cent(i80g);
i80c = find(det_circ >= 0.8, 1, 'first');  C80_circ = cent(i80c);
i80p = find(det_phase>= 0.8, 1, 'first');  C80_phase = cent(i80p);

i90g = find(det_glm  >= 0.9, 1, 'first');  C90_glm  = cent(i90g);
i90c = find(det_circ >= 0.9, 1, 'first');  C90_circ = cent(i90c);
i90p = find(det_phase>= 0.9, 1, 'first');  C90_phase = cent(i90p);

fprintf('C50: GLM=%.2f, Circ=%.2f, Phase=%.2f | C80: GLM=%.2f, Circ=%.2f, Phase=%.2f | C90: GLM=%.2f, Circ=%.2f, Phase=%.2f\n', ...
    C50_glm, C50_circ, C50_phase, C80_glm, C80_circ, C80_phase, C90_glm, C90_circ, C90_phase);

% (Optional) SNR@80%% power (uses sig_snr bins)
snr80_glm   = mean(sig_snr(bin==i80g), 'omitnan');
snr80_circ  = mean(sig_snr(bin==i80c), 'omitnan');
snr80_phase = mean(sig_snr(bin==i80p), 'omitnan');
fprintf('SNR@80%%: GLM=%.1f dB, Circ=%.1f dB, Phase=%.1f dB\n', snr80_glm, snr80_circ, snr80_phase);

%% ===================== RUNTIME COMPARISON =====================
% --- Subsample AY to lighten load ---
tmpInd = round(linspace(1, length(cohGrid), 100));
AYsub  = AY(:,:,tmpInd);

% Update runner handles to use subsampled data
glm_runner   = @() local_run_glm(AX, AYsub);  % returns p_glm (F x Ncoh)
circ_runner  = @() local_run_circ(AX, AYsub, nPerm); % returns p_circ
phase_runner = @() local_run_phase(AX, AYsub, nPerm); % returns p_phase

% Warm-up once (JIT etc.)
glm_runner();  circ_runner();  phase_runner();

% --- A) Single-setting timing (e.g., nPerm already set to 2000) ---
nRepeat = 10;
t_glm   = arrayfun(@(~) timeit(glm_runner,1),   1:nRepeat);
t_circ  = arrayfun(@(~) timeit(circ_runner,1),  1:nRepeat);
t_phase = arrayfun(@(~) timeit(phase_runner,1), 1:nRepeat);


% --- B) Scaling vs number of surrogates ---
permList = [100 200 500 1000 2000 4000];
Tg = zeros(size(permList));
Tc = zeros(size(permList));
Tp = zeros(size(permList));

% Pre-build a GLM handle that ignores nPerm (flat curve expected)
glm_handle = @() local_run_glm(AX, AYsub);

for k = 1:numel(permList)
    np = permList(k);
    circ_handle  = @() local_run_circ(AX, AYsub, np);
    phase_handle = @() local_run_phase(AX, AYsub, np);

    % One warmup each
    circ_handle(); phase_handle();

    Tg(k) = timeit(glm_handle,   1);
    Tc(k) = timeit(circ_handle,  1);
    Tp(k) = timeit(phase_handle, 1);
end

%save('runtime_results2.mat', 'nPerm','nRepeat', 't_glm','t_circ','t_phase','permList','Tg','Tc','Tp');
%% === Replot from saved timings ===
% After you've computed: nPerm, nRepeat, t_glm, t_circ, t_phase,
% and the scaling arrays: permList, Tg, Tc, Tp
%save('runtime_results.mat', 'nPerm','nRepeat', 't_glm','t_circ','t_phase','permList','Tg','Tc','Tp');


%load('runtime_results.mat', 'nPerm','nRepeat','t_glm','t_circ','t_phase','permList','Tg','Tc','Tp');

meds  = [median(t_circ) median(t_phase) median(t_glm)];
iqrs  = [iqr(t_circ)    iqr(t_phase) iqr(t_glm)];
stdevs = [std(t_circ), std(t_phase), std(t_glm)];
names = {'Circ. shift','Phase rand','GLM'};

pos = 1:3;

figure('Position',[260 280 520 360]); hold on;
b = bar(pos,meds,'BarWidth', 0.4); b.FaceColor = 'flat';
b.CData = [color_cir; color_phr; color_glm]; % blue/orange/yellow
errorbar(pos, meds, stdevs, stdevs, 'k.', 'LineWidth',1);
set(gca,'XTick',pos,'XTickLabel',names,'XLim',[0.5 3.5]);
ylabel('Time (s)'); set(gca,'XTickLabel',names);
title(sprintf('Runtime @ n_{perm}=%d (median \\pm std over %d runs)', nPerm, nRepeat));
grid on; box off;

fprintf('\n== RUNTIME @ nPerm=%d ==\n', nPerm);
fprintf('Circ  : median %.3fs (std %.3fs)\n', meds(1), stdevs(1));
fprintf('Phase : median %.3fs (std %.3fs)\n', meds(2), stdevs(2));
fprintf('GLM   : median %.3fs (std %.3fs)\n', meds(3), stdevs(3));
fprintf('Speedup vs circ: %.1fx; vs phase: %.1fx\n', meds(1)/meds(3), meds(2)/meds(3));


figure('Position',[260 280 620 380]); hold on;
plot(permList, Tc, '-d', 'LineWidth',1.8, Color=color_cir);
plot(permList, Tp, '-o','LineWidth',1.8, Color=color_phr);
plot(permList, Tg, '-o', 'LineWidth',1.8, Color=color_glm);
set(gca,'YScale','log'); grid on; box off;
xlabel('n_{perm}'); ylabel('Time (s, log scale)');
legend({'Circ. shift','Phase rand','GLM'}, 'Location','northwest','box','off');
title('Runtime scaling vs number of surrogates');
%%
% --- Inputs: one vector per method (same length, e.g., 10 timeit repeats)
% t_glm, t_circ, t_phase

% If you happened to have Tg/Tc/Tp instead, map them once and move on:
% t_glm = Tg; t_circ = Tc; t_phase = Tp;

% ---------- Helpers (log-domain geom. mean + 95% CI, paired ratio CI) ----------
gm_ci = @(x) deal( ...                               % geometric mean & 95% CI
    exp(mean(log(x))), ...
    exp(mean(log(x)) + tinv([0.025 0.975], numel(x)-1) .* std(log(x))/sqrt(numel(x))) );

ratio_ci_paired = @(a,b) deal( ...                   % speedup a/b with paired CI
    exp(mean(log(a)-log(b))), ...
    exp(mean(log(a)-log(b)) + tinv([0.025 0.975], numel(a)-1) .* std(log(a)-log(b))/sqrt(numel(a))) );

% ---------- Geometric means (95% CI) ----------
[gm_glm,   ci_glm]   = gm_ci(t_glm);
[gm_circ,  ci_circ]  = gm_ci(t_circ);
[gm_phase, ci_phase] = gm_ci(t_phase);

% ---------- Speedups (paired ratios, 95% CI) ----------
[s_cg,  ci_cg]  = ratio_ci_paired(t_circ,  t_glm);    % Circ / GLM
[s_pg,  ci_pg]  = ratio_ci_paired(t_phase, t_glm);    % Phase / GLM

% ---------- Paired tests on log-times ----------
[p_wil_gc, ~, ~] = signrank(log(t_glm),  log(t_circ));   % GLM vs Circ
[p_wil_gp, ~, ~] = signrank(log(t_glm),  log(t_phase));  % GLM vs Phase
[~, p_t_gc]      = ttest(   log(t_glm),  log(t_circ));   % optional parametric
[~, p_t_gp]      = ttest(   log(t_glm),  log(t_phase));

% ---------- Printouts ----------
fprintf('Geometric means (95%% CI): GLM %.3gs [%.3g, %.3g], Circ %.3gs [%.3g, %.3g], Phase %.3gs [%.3g, %.3g]\n', ...
    gm_glm, ci_glm(1), ci_glm(2), gm_circ, ci_circ(1), ci_circ(2), gm_phase, ci_phase(1), ci_phase(2));

fprintf('Speedups (paired ratios, 95%% CI): Circ/GLM = %.1fx [%.1f, %.1f]; Phase/GLM = %.1fx [%.1f, %.1f]\n', ...
    s_cg, ci_cg(1), ci_cg(2), s_pg, ci_pg(1), ci_pg(2));

fprintf('Wilcoxon p-values (log-time): GLM vs Circ = %.5f; GLM vs Phase = %.5f\n', p_wil_gc, p_wil_gp);
fprintf('(Paired t-test p-values, log-time): GLM vs Circ = %.5f; GLM vs Phase = %.5f\n', p_t_gc, p_t_gp);



%% ===================== Local runners (use your exact formulas) =====================
function p_glm = local_run_glm(AX, AY)
% GLM p-values at every frequency and target (identical to your code)
F = size(AX,2); Ncoh = size(AY,3);
p_glm = nan(F, Ncoh);
for ci = 1:Ncoh
    blx = AX(:,:,1);                     % T x F
    bly = AY(:,:,ci);                    % T x F
    [~, dv, ~] = complexglm(bly, blx, 'diagonly', true, 'intercept', false);
    p_glm(:,ci) = 1 - chi2cdf(dv(:), 2); % complex LRT ~ chi2(2)
end
end

function p_circ = local_run_circ(AX, AY, nPerm)
% Build circ-shift surrogates (same as your script)
T  = size(AX,1); F = size(AX,2); Ncoh = size(AY,3);
D = zeros(T,1,1,nPerm, 'like', AX);
rshifts = randi([0, T-1], nPerm, 1);
for p = 1:nPerm, D(rshifts(p)+1,1,1,p) = 1; end
AXs = ifft( fft(AX,[],1) .* fft(D,[],1), [], 1 );   % T x F x 1 x nPerm

% Coherence function (same as yours)
cohfun = @(X,Y) squeeze( ...
    abs(sum(X .* conj(Y), 1)) ./ ...
    max(sqrt(sum(abs(X).^2, 1) .* sum(abs(Y).^2, 1)), eps) );

% Observed
coh_obs = cohfun(AX, AY);                 % F x Ncoh
coh_obs_exp = reshape(coh_obs, [F 1 Ncoh]);

% Surrogate coherence & p
coh_surr = nan(F, nPerm, Ncoh);
for p = 1:nPerm
    coh_surr(:,p,:) = cohfun(AXs(:,:,:,p), AY);
end
p_circ = squeeze(mean(coh_obs_exp <= coh_surr, 2)); % F x Ncoh
end

function p_phase = local_run_phase(AX, AY, nPerm)
% Phase-randomized surrogates (same as your script)
AXs = AX .* exp(1i*2*pi*rand([size(AX) 1 nPerm]));

cohfun = @(X,Y) squeeze( ...
    abs(sum(X .* conj(Y), 1)) ./ ...
    max(sqrt(sum(abs(X).^2, 1) .* sum(abs(Y).^2, 1)), eps) );

F = size(AX,2); Ncoh = size(AY,3);
coh_obs = cohfun(AX, AY);
coh_obs_exp = reshape(coh_obs, [F 1 Ncoh]);

coh_surr = nan(F, nPerm, Ncoh);
for p = 1:nPerm
    coh_surr(:,p,:) = cohfun(AXs(:,:,:,p), AY);
end
p_phase = squeeze(mean(coh_obs_exp <= coh_surr, 2)); % F x Ncoh
end


%% --- Local helpers (1-liners) ---
function y = ternary(cond,a,b), if cond, y=a; else, y=b; end, end
function q = fdr_bh_adjust_col(p)
p = p(:);
m = numel(p);
[ps, idx] = sort(p);
ranks = (1:m).';
qraw = (m ./ ranks) .* ps;
qraw = flipud(cummin(flipud(qraw)));
q = zeros(size(p));
q(idx) = min(qraw, 1);
end

function [meanLog, propSig] = local_hist3_curves(cohVals, logVals, cohCtrs, logCtrs, thrlog)
[H, C] = hist3([cohVals(:), logVals(:)], 'Ctrs', {cohCtrs, logCtrs});  % H: nC x nP
rows = sum(H,2); rows(rows==0)=eps;
Hn = H ./ rows;                          % row-normalize
meanLog = Hn * C{2}.';                   % E[log | coh-bin]
propSig = Hn * (C{2}.' > thrlog);        % P(log > thr | coh-bin)
end

function [tpr, fpr, auc] = local_roc(score, y)
    score = score(:); y = logical(y(:));
    [~,ord] = sort(score,'descend');
    y = y(ord);
    P = sum(y); N = numel(y) - P;
    tp = cumsum(y);
    fp = cumsum(~y);
    tpr = [0; tp / max(P, eps); 1];
    fpr = [0; fp / max(N, eps); 1];
    auc = trapz(fpr, tpr);
end

function [tpr_pt, fpr_pt] = local_point_at_threshold(score, y, thr_log10q)
% Return the ROC point when using threshold on -log10(q)
y = logical(y(:));
s = score(:);
yhat = s >= thr_log10q;         % predict positive if -log10(q) ≥ threshold
P = sum(y); N = numel(y) - P;
tp = sum(yhat & y);
fp = sum(yhat & ~y);
tpr_pt = tp / max(P, eps);
fpr_pt = fp / max(N, eps);
end



function cmap = viridis_map(n)
% Approximate viridis using 10 control points (RGB in 0–1)
pts = [0.267,0.005,0.329;  0.283,0.141,0.458; 0.254,0.265,0.530; 0.207,0.372,0.553; ...
       0.164,0.471,0.558; 0.128,0.567,0.551; 0.135,0.659,0.518; 0.267,0.749,0.441; ...
       0.570,0.835,0.310; 0.8,0.906,0.144; 1, 0.98, 0.144];
x = linspace(0,1,size(pts,1));
xi = linspace(0,1, ternary(n>0,n,256));
cmap = flip([interp1(x,pts(:,1),xi,'pchip')', ...
        interp1(x,pts(:,2),xi,'pchip')', ...
        interp1(x,pts(:,3),xi,'pchip')']);
end


