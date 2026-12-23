% EL4033 - CART-POLE: DISCRETE LQR vs MLP IMITATION LEARNING
% Parameter fisik mengikuti laporan: M=0.32 kg, m=0.175 kg, L=0.32 m, g=9.8 m/s^2
% Tujuan: melatih MLP agar meniru LQR, bukan mengalahkan LQR.

clear; clc; close all;
rng(21,'twister');

% [1] KONFIGURASI
P.M   = 0.32;      % massa cart [kg]
P.m   = 0.175;     % massa batang [kg]
P.L   = 0.32;      % panjang batang [m]
P.ell = P.L/2;     % jarak engsel ke COM [m]
P.Jp  = P.m*P.L^2/3;   % inersia terhadap engsel [kg m^2]
P.g   = 9.8;       % gravitasi [m/s^2]
P.b   = 0.0;       % gesekan cart diabaikan

Ts = 0.010;        % update gaya tiap 10 ms
Tfinal = 5.0;      % tiap trial 5 s
N = round(Tfinal/Ts);

Fmax = 2.0;        % batas gaya +/- 2 N
xsafe = 0.12;      % cart harus dalam +/- 0.12 m
successAngle = deg2rad(2);
successWindow = 1.0;

% Bobot LQR (Bryson's rule, sesuai laporan)
Q = diag([32.83, 0.25, 156.25, 16]);
R = 1;

% Pembagian dataset: 70 train, 15 val, 15 test
nTrials = 100;  nTrainTrials = 70;  nValTrials = 15;  nTestTrials = 15;
nEpoch = 150;  batchSize = 256;  learningRate = 1e-3;

% Rentang kondisi awal sesuai spesifikasi
initialAngleMax = 8;       % [deg]
initialOmegaMax = 0.12;    % [rad/s]
initialXMax     = 0.025;   % [m]
initialVMax     = 0.03;    % [m/s]
terminateAngle  = deg2rad(70);

fprintf('\n==========================================================\n');
fprintf(' CART-POLE: LQR vs MLP IMITATION LEARNING\n');
fprintf(' M=%.2f, m=%.3f, L=%.2f, g=%.1f\n',P.M,P.m,P.L,P.g);
fprintf(' Sudut awal: +/- %.1f deg, Fmax = %.2f N, Ts = %.3f s\n',...
    initialAngleMax,Fmax,Ts);
fprintf(' Rail: +/- %.2f m, kriteria sukses: |theta|<=2 deg pada 1 s terakhir\n',...
    xsafe);
fprintf('==========================================================\n');

% [2] LINEARISASI + LQR DISKRET
fprintf('\n[2] Desain LQR diskret...\n');
[Ac,Bc] = linearizeCartPole(P);
sysd = c2d(ss(Ac,Bc,eye(4),zeros(4,1)),Ts,'zoh');
Ad = sysd.A; Bd = sysd.B;
[Kdlqr,~,eigCL] = dlqr(Ad,Bd,Q,R);

fprintf('    K = [% .5f % .5f % .5f % .5f]\n',Kdlqr);
fprintf('    spectral radius open-loop  = %.5f\n',max(abs(eig(Ad))));
fprintf('    spectral radius closed-loop = %.5f\n',max(abs(eigCL)));

% [3] GENERATE DATASET DARI LQR EXPERT
fprintf('\n[3] Generate %d episode LQR expert...\n',nTrials);
Xepisode = cell(nTrials,1);
Yepisode = cell(nTrials,1);
initialStates = zeros(4,nTrials);

for ep = 1:nTrials
    s0 = sampleInitialState(ep,initialAngleMax,initialOmegaMax,...
        initialXMax,initialVMax);
    initialStates(:,ep) = s0;
    [S,F] = simulateEpisode(s0,@(s)-Kdlqr*s,P,Ts,N,Fmax,xsafe,...
        terminateAngle,[]);
    valid = all(isfinite(S(:,1:N)),1) & isfinite(F(1:N));
    Xepisode{ep} = S(:,find(valid));
    Yepisode{ep} = F(valid);
end

idxTrain = 1:nTrainTrials;
idxVal   = nTrainTrials+(1:nValTrials);
idxTest  = nTrainTrials+nValTrials+1:nTrials;

if any(cellfun(@isempty,Xepisode))
    error('Ada episode kosong. Periksa kondisi awal / limit aktuator.');
end

Xtr = cat(2,Xepisode{idxTrain});  Ytr = cat(2,Yepisode{idxTrain});
Xva = cat(2,Xepisode{idxVal});    Yva = cat(2,Yepisode{idxVal});
Xte = cat(2,Xepisode{idxTest});   Yte = cat(2,Yepisode{idxTest});

% Normalisasi z-score hanya dari data training
muX = mean(Xtr,2);  sigX = std(Xtr,0,2);  sigX(sigX<1e-8)=1;
XtrN = (Xtr-muX)./sigX;  XvaN = (Xva-muX)./sigX;  XteN = (Xte-muX)./sigX;

muY = mean(Ytr);  sigY = std(Ytr);  if sigY<1e-8, sigY=1; end
YtrN = (Ytr-muY)/sigY;  YvaN = (Yva-muY)/sigY;  YteN = (Yte-muY)/sigY;

fprintf('    Sampel: train=%d, val=%d, test=%d\n',...
    size(Xtr,2),size(Xva,2),size(Xte,2));
fprintf('    |theta| max training = %.2f deg\n',...
    max(abs(rad2deg(Xtr(1,:)))));
fprintf('    |x| max training     = %.3f m (rail=%.3f)\n',...
    max(abs(Xtr(3,:))),xsafe);

% [4] TRAINING MLP (IMITASI)
fprintf('\n[4] Training MLP 4-64-64-1 (imitasi LQR)...\n');
net = initializeMLP(4,64,64,1);
[net,trainLoss,valLoss,bestEp] = trainMLPAdam( ...
    net,XtrN,YtrN,XvaN,YvaN,nEpoch,batchSize,learningRate);

% [5] EVALUASI IMITASI PADA TEST SET
fprintf('\n[5] Evaluasi imitasi pada test set...\n');
YpredTestN = predictMLP(net,XteN);
YpredTest  = YpredTestN*sigY + muY;
mseForceTest = mean((YpredTest-Yte).^2);
rmseForceTest = sqrt(mseForceTest);
fprintf('    MSE  gaya test = %.6g N^2\n',mseForceTest);
fprintf('    RMSE gaya test = %.6g N\n',rmseForceTest);
fprintf('    RMSE relatif   = %.2f%% dari Fmax\n',...
    100*rmseForceTest/Fmax);

% [6] UJI NOMINAL +/-8 DEG
fprintf('\n[6] Uji nominal (+/- %.1f deg)...\n',initialAngleMax);
nominalIC = [deg2rad(initialAngleMax),0,0,0; ...
             -deg2rad(initialAngleMax),0,0,0]';
nominalResults = struct([]);
for k = 1:size(nominalIC,2)
    s0 = nominalIC(:,k);
    [Sl,Fl] = simulateEpisode(s0,@(s)-Kdlqr*s,P,Ts,N,Fmax,xsafe,...
        terminateAngle,[]);
    [Sm,Fm] = simulateEpisode(s0,@(s)mlpController(net,s,muX,sigX,muY,sigY),...
        P,Ts,N,Fmax,xsafe,terminateAngle,[]);
    nominalResults(k).s0 = s0;
    nominalResults(k).LQR = Sl;  nominalResults(k).MLP = Sm;
    nominalResults(k).FLQR = Fl; nominalResults(k).FMLP = Fm;
    nominalResults(k).metricLQR = episodeMetrics(Sl,Fl,Ts,...
        successAngle,successWindow,xsafe);
    nominalResults(k).metricMLP = episodeMetrics(Sm,Fm,Ts,...
        successAngle,successWindow,xsafe);
    fprintf('    IC %d: LQR sukses=%d, MLP sukses=%d\n',...
        k, nominalResults(k).metricLQR.success,...
        nominalResults(k).metricMLP.success);
end

% [7] UJI HELD-OUT TEST
fprintf('\n[7] Uji held-out test (%d trial)...\n',nTestTrials);
testMetrics = [];
testTrajectories = cell(nTestTrials,2);
for j = 1:nTestTrials
    ep = idxTest(j);
    s0 = initialStates(:,ep);
    [Sl,Fl] = simulateEpisode(s0,@(s)-Kdlqr*s,P,Ts,N,Fmax,xsafe,...
        terminateAngle,[]);
    [Sm,Fm] = simulateEpisode(s0,@(s)mlpController(net,s,muX,sigX,muY,sigY),...
        P,Ts,N,Fmax,xsafe,terminateAngle,[]);
    ml = episodeMetrics(Sl,Fl,Ts,successAngle,successWindow,xsafe);
    mm = episodeMetrics(Sm,Fm,Ts,successAngle,successWindow,xsafe);
    testMetrics(j,:) = [j, ml.success, ml.settlingTime, ml.rmseDeg, ml.maxAbsX, ...
                           mm.success, mm.settlingTime, mm.rmseDeg, mm.maxAbsX];
    testTrajectories{j,1} = Sl;
    testTrajectories{j,2} = Sm;
end

lqrSuccess = testMetrics(:,2) > 0.5;
mlpSuccess = testMetrics(:,6) > 0.5;

fprintf('    LQR success rate: %.1f%%\n',100*mean(lqrSuccess));
fprintf('    MLP success rate: %.1f%%\n',100*mean(mlpSuccess));
if any(lqrSuccess)
    fprintf('    LQR RMSE (sukses): %.4f +/- %.4f deg\n',...
        mean(testMetrics(lqrSuccess,4)),std(testMetrics(lqrSuccess,4)));
end
if any(mlpSuccess)
    fprintf('    MLP RMSE (sukses): %.4f +/- %.4f deg\n',...
        mean(testMetrics(mlpSuccess,8)),std(testMetrics(mlpSuccess,8)));
end

gapSuccess = abs(mean(lqrSuccess)-mean(mlpSuccess));
fprintf('    Gap success rate = %.1f poin persen\n',100*gapSuccess);
if gapSuccess < 0.10
    fprintf('    -> MLP berhasil meniru LQR.\n');
else
    fprintf('    -> MLP tertinggal dari LQR; periksa training/arsitektur.\n');
end

% [8] ANALISIS LOKAL MLP DI SEKITAR EKUILIBRIUM
fprintf('\n[8] Analisis lokal MLP...\n');
Fzero = mlpController(net,zeros(4,1),muX,sigX,muY,sigY);
delta = 1e-5;
G = zeros(1,4);
for q = 1:4
    e = zeros(4,1); e(q)=delta;
    fp = mlpController(net, e,muX,sigX,muY,sigY);
    fm = mlpController(net,-e,muX,sigX,muY,sigY);
    G(q) = (fp-fm)/(2*delta);
end
fprintf('    F_MLP(0) = %.6f N (ideal 0)\n',Fzero);
fprintf('    G_MLP = [% .4f % .4f % .4f % .4f]\n',G);
fprintf('    -K    = [% .4f % .4f % .4f % .4f]\n',-Kdlqr);

% [9] PLOT
plotEigenvalueAnalysis(Ad,Bd,Kdlqr);
plotImitationDiagnostics(YpredTest,Yte,Xte,Fmax);
plotTrainingCurve(trainLoss,valLoss,bestEp);
plotNominalResponses(nominalResults,Ts,Tfinal,xsafe);
plotTestComparison(testMetrics);
plotTestDistribution(testMetrics);
plotTestTrajectories(testTrajectories,Ts,4,xsafe);
plotLocalAnalysis(G,-Kdlqr,Fzero);
plotAngleSweep(net,muX,sigX,muY,sigY,P,Ts,N,Fmax,xsafe,terminateAngle,...
    Kdlqr,successAngle,successWindow);
animateCartPole(0:Ts:Tfinal,nominalResults(1).LQR,nominalResults(1).MLP,xsafe);

% [10] SIMPAN HASIL
summaryTable = array2table(testMetrics,'VariableNames',...
 {'TestTrial','LQR_Success','LQR_Settling_s','LQR_RMSE_deg','LQR_MaxAbsX_m',...
  'MLP_Success','MLP_Settling_s','MLP_RMSE_deg','MLP_MaxAbsX_m'});
writetable(summaryTable,'EL4033_test_metrics.csv');
save('EL4033_LQR_MLP_results.mat','P','Ts','Tfinal','Fmax','xsafe','Q','R',...
    'Ad','Bd','Kdlqr','net','muX','sigX','muY','sigY',...
    'trainLoss','valLoss','bestEp','mseForceTest','rmseForceTest',...
    'nominalResults','testMetrics','initialStates','idxTrain','idxVal','idxTest',...
    'initialAngleMax','terminateAngle');
fprintf('\n[10] Tersimpan: EL4033_test_metrics.csv, EL4033_LQR_MLP_results.mat\n');

% ====================== FUNGSI LOKAL ================================

function [A,B] = linearizeCartPole(P)
    M=P.M; m=P.m; ell=P.ell; J=P.Jp; g=P.g; b=P.b;
    D=(M+m)*J-(m*ell)^2;
    A=zeros(4); B=zeros(4,1);
    A(1,2)=1; A(3,4)=1;
    A(2,1)=((M+m)*m*g*ell)/D;
    A(2,4)=(m*ell*b)/D;
    A(4,1)=-(m^2*g*ell^2)/D;
    A(4,4)=-(J*b)/D;
    B(2)=-m*ell/D;
    B(4)=J/D;
end

function s0=sampleInitialState(ep,angleMax,omegaMax,xMax,vMax)
    % Grid sudut awal +-2..8 deg, lalu dibatasi oleh angleMax
    baseAngles = [2 4 6 8];
    angleSet = deg2rad([-baseAngles, baseAngles]);
    theta = angleSet(mod(ep-1,numel(angleSet))+1);
    theta = theta + deg2rad((rand-0.5)*0.5);
    theta = max(min(theta,deg2rad(angleMax)), -deg2rad(angleMax));
    omega = (2*rand-1)*omegaMax;
    x     = (2*rand-1)*xMax;
    v     = (2*rand-1)*vMax;
    s0 = [theta;omega;x;v];
end

function [S,F]=simulateEpisode(s0,controller,P,Ts,N,Fmax,xsafe,...
        terminateAngle,disturbance)
    % Integrasi RK4; episode berhenti jika keluar rail atau sudut ekstrem
    S=nan(4,N+1); F=nan(1,N);
    S(:,1)=s0;
    for k=1:N
        s=S(:,k);
        if any(~isfinite(s)), break; end
        if abs(s(3))>xsafe || abs(s(1))>terminateAngle, break; end
        fraw=controller(s);
        f=max(min(fraw,Fmax),-Fmax);
        if ~isempty(disturbance)
            f=f+disturbance(k);
            f=max(min(f,Fmax),-Fmax);
        end
        F(k)=f;
        k1=cartPoleODE(s,f,P);
        k2=cartPoleODE(s+0.5*Ts*k1,f,P);
        k3=cartPoleODE(s+0.5*Ts*k2,f,P);
        k4=cartPoleODE(s+Ts*k3,f,P);
        S(:,k+1)=s+(Ts/6)*(k1+2*k2+2*k3+k4);
    end
end

function ds=cartPoleODE(s,F,P)
    th=s(1); om=s(2); v=s(4);
    M=P.M; m=P.m; ell=P.ell; J=P.Jp; g=P.g; b=P.b;
    rhs1=F-b*v+m*ell*sin(th)*om^2;
    rhs2=m*g*ell*sin(th);
    H=[M+m, m*ell*cos(th); m*ell*cos(th), J];
    acc=H\[rhs1;rhs2];
    ds=[om;acc(2);v;acc(1)];
end

function net=initializeMLP(nIn,nH1,nH2,nOut)
    % Inisialisasi He untuk ReLU
    net.W1=randn(nH1,nIn)*sqrt(2/nIn); net.b1=zeros(nH1,1);
    net.W2=randn(nH2,nH1)*sqrt(2/nH1); net.b2=zeros(nH2,1);
    net.W3=randn(nOut,nH2)*sqrt(2/nH2); net.b3=zeros(nOut,1);
end

function [net,trLoss,vaLoss,bestEp]=trainMLPAdam(net,X,Y,Xv,Yv,nEpoch,batchSize,lr)
    n=size(X,2); beta1=0.9; beta2=0.999; epsAdam=1e-8;
    names={'W1','b1','W2','b2','W3','b3'};
    m=struct(); v=struct();
    for i=1:numel(names)
        m.(names{i})=zeros(size(net.(names{i})));
        v.(names{i})=zeros(size(net.(names{i})));
    end
    trLoss=zeros(nEpoch,1); vaLoss=zeros(nEpoch,1); iter=0;
    bestVal=inf; bestNet=net; bestEp=1;
    for ep=1:nEpoch
        order=randperm(n);
        for st=1:batchSize:n
            ids=order(st:min(st+batchSize-1,n));
            xb=X(:,ids); yb=Y(:,ids);
            [yp,cache]=forwardMLP(net,xb);
            d3=2*(yp-yb)/numel(yb);
            gW3=d3*cache.a2'; gb3=sum(d3,2);
            d2=(net.W3'*d3).*(cache.z2>0);
            gW2=d2*cache.a1'; gb2=sum(d2,2);
            d1=(net.W2'*d2).*(cache.z1>0);
            gW1=d1*xb'; gb1=sum(d1,2);
            grads={gW1,gb1,gW2,gb2,gW3,gb3};
            iter=iter+1;
            for q=1:numel(names)
                nm=names{q}; grad=grads{q};
                m.(nm)=beta1*m.(nm)+(1-beta1)*grad;
                v.(nm)=beta2*v.(nm)+(1-beta2)*(grad.^2);
                mh=m.(nm)/(1-beta1^iter); vh=v.(nm)/(1-beta2^iter);
                net.(nm)=net.(nm)-lr*mh./(sqrt(vh)+epsAdam);
            end
        end
        yp=forwardMLP(net,X); trLoss(ep)=mean((yp-Y).^2);
        yvp=forwardMLP(net,Xv); vaLoss(ep)=mean((yvp-Yv).^2);
        if vaLoss(ep)<bestVal
            bestVal=vaLoss(ep); bestNet=net; bestEp=ep;
        end
        if ep==1 || mod(ep,25)==0
            fprintf('      epoch %3d/%3d | train %.4g | val %.4g\n',...
                ep,nEpoch,trLoss(ep),vaLoss(ep));
        end
    end
    % Kembalikan bobot terbaik (early stopping)
    net=bestNet;
    fprintf('    Best val epoch = %d (MSE %.4g)\n',bestEp,bestVal);
end

function [y,c]=forwardMLP(net,x)
    z1=net.W1*x+net.b1; a1=max(0,z1);
    z2=net.W2*a1+net.b2; a2=max(0,z2);
    y=net.W3*a2+net.b3;
    if nargout>1, c.z1=z1; c.a1=a1; c.z2=z2; c.a2=a2; end
end

function y=predictMLP(net,x)
    y=forwardMLP(net,x);
end

function f=mlpController(net,s,muX,sigX,muY,sigY)
    sn=(s-muX)./sigX;
    yn=forwardMLP(net,sn);
    f=yn*sigY+muY;
end

function met=episodeMetrics(S,F,Ts,angleTol,window,xsafe)
    n=size(S,2)-1; valid=find(all(isfinite(S),1));
    if isempty(valid), last=1; else, last=max(valid); end
    S=S(:,1:last);
    if last<2
        met.success=false; met.settlingTime=NaN; met.rmseDeg=NaN; met.maxAbsX=NaN; return;
    end
    t=(0:last-1)*Ts;
    th=S(1,:); x=S(3,:);
    inRail=all(abs(x)<=xsafe);              % cart dalam track seluruh trial
    nWindow=max(1,round(window/Ts));
    if numel(th)>=nWindow
        stableEnd=all(abs(th(end-nWindow+1:end))<=angleTol);  % 1 s terakhir
    else
        stableEnd=false;
    end
    % Sukses = tetap di rail, stabil di akhir, dan simulasi tidak terpotong
    met.success = inRail && stableEnd && last==(size(F,2)+1);
    met.rmseDeg = sqrt(mean(rad2deg(th).^2));
    met.maxAbsX = max(abs(x));
    met.settlingTime=NaN;
    if met.success
        for q=1:numel(th)
            if all(abs(th(q:end))<=angleTol)
                met.settlingTime=t(q); break;
            end
        end
    end
end

% ---------- FUNGSI PLOT ---------------------------------------------

function plotEigenvalueAnalysis(Ad,Bd,K)
    figure('Name','Validasi LQR: eigenvalue','Color','w');
    th = linspace(0,2*pi,300);
    plot(cos(th),sin(th),'k--','LineWidth',1.2); hold on;
    ev_open = eig(Ad);
    ev_cl   = eig(Ad - Bd*K);
    plot(real(ev_open),imag(ev_open),'rx','MarkerSize',12,'LineWidth',2.5);
    plot(real(ev_cl),imag(ev_cl),'bx','MarkerSize',12,'LineWidth',2.5);
    grid on; axis equal;
    xlim([-1.5 1.5]); ylim([-1.5 1.5]);
    xlabel('Re(\lambda)'); ylabel('Im(\lambda)');
    legend('Unit circle','Open-loop','Closed-loop LQR','Location','best');
    title(sprintf('Stabilitas: rho_{open}=%.3f, rho_{closed}=%.3f',...
        max(abs(ev_open)),max(abs(ev_cl))));
end

function plotImitationDiagnostics(Ypred, Yexp, Xte, Fmax)
    figure('Name','Imitasi: prediksi vs expert','Color','w',...
        'Position',[80 80 1100 700]);
    tiledlayout(2,2,'TileSpacing','compact');

    nexttile;
    scatter(Yexp, Ypred, 6, 'filled'); hold on;
    lim = [-Fmax Fmax];
    plot(lim, lim, 'r--','LineWidth',1.5);
    grid on; axis equal;
    xlabel('F_{expert} (N)'); ylabel('F_{MLP} (N)');
    title(sprintf('Scatter (N=%d)',numel(Yexp)));
    xlim(lim); ylim(lim);

    nexttile;
    err = Ypred - Yexp;
    histogram(err, 60, 'Normalization','pdf'); hold on;
    xline(0,'r--'); grid on;
    xlabel('Error F_{MLP} - F_{expert} (N)'); ylabel('PDF');
    title(sprintf('RMSE = %.4f N (%.2f%% skala)',...
        sqrt(mean(err.^2)), 100*sqrt(mean(err.^2))/Fmax));

    nexttile;
    scatter(abs(rad2deg(Xte(1,:))), abs(err), 6, 'filled'); grid on;
    xlabel('|\theta| (deg)'); ylabel('|error| (N)');
    title('Error vs |angle|');

    nexttile;
    scatter(abs(Xte(3,:)), abs(err), 6, 'filled'); grid on;
    xlabel('|x| (m)'); ylabel('|error| (N)');
    title('Error vs |cart position|');
end

function plotTrainingCurve(trainLoss,valLoss,bestEp)
    figure('Name','Training curve','Color','w');
    semilogy(trainLoss,'LineWidth',1.4); hold on;
    semilogy(valLoss,'LineWidth',1.4);
    xline(bestEp,'k--','LineWidth',1.2);
    grid on;
    xlabel('Epoch'); ylabel('Normalized MSE');
    legend('Train','Validation',sprintf('Best epoch = %d',bestEp),...
        'Location','best');
    title('Training curve (early stopping on best val)');
end

function plotNominalResponses(nominalResults,Ts,Tfinal,xsafe)
    t = 0:Ts:Tfinal;
    for k=1:numel(nominalResults)
        figure('Name',sprintf('Nominal %d',k),'Color','w',...
            'Position',[100 100 900 700]);
        tiledlayout(4,1,'TileSpacing','compact');

        nexttile;
        plot(t,rad2deg(nominalResults(k).LQR(1,:)),'LineWidth',1.4); hold on;
        plot(t,rad2deg(nominalResults(k).MLP(1,:)),'--','LineWidth',1.4);
        yline(2,':'); yline(-2,':'); grid on;
        ylabel('\theta (deg)'); legend('LQR','MLP','\pm2 deg','Location','best');
        title(sprintf('Initial angle = %.1f deg',...
            rad2deg(nominalResults(k).s0(1))));

        nexttile;
        plot(t,nominalResults(k).LQR(3,:),'LineWidth',1.4); hold on;
        plot(t,nominalResults(k).MLP(3,:),'--','LineWidth',1.4);
        yline(xsafe,':'); yline(-xsafe,':'); grid on;
        ylabel('x (m)'); legend('LQR','MLP','rail','Location','best');

        nexttile;
        stairs(t(1:numel(nominalResults(k).FLQR)),nominalResults(k).FLQR,...
            'LineWidth',1.2); hold on;
        stairs(t(1:numel(nominalResults(k).FMLP)),nominalResults(k).FMLP,...
            '--','LineWidth',1.2);
        grid on; ylabel('F (N)'); legend('LQR','MLP','Location','best');

        nexttile;
        n = min(size(nominalResults(k).LQR,2),size(nominalResults(k).MLP,2));
        plot(t(1:n), rad2deg(nominalResults(k).LQR(1,1:n) - ...
                             nominalResults(k).MLP(1,1:n)),'LineWidth',1.2);
        grid on; ylabel('\theta_{LQR} - \theta_{MLP} (deg)');
        xlabel('Time (s)');
        title('Selisih sudut');
    end
end

function plotTestComparison(testMetrics)
    lqrS = testMetrics(:,2)>0.5;  mlpS = testMetrics(:,6)>0.5;
    lqrRMSE = testMetrics(lqrS,4); mlpRMSE = testMetrics(mlpS,8);
    lqrSet = testMetrics(lqrS,3); mlpSet = testMetrics(mlpS,7);
    lqrX = testMetrics(:,5); mlpX = testMetrics(:,9);

    figure('Name','Perbandingan test set','Color','w',...
        'Position',[120 120 1000 650]);
    tiledlayout(2,2,'TileSpacing','compact');

    nexttile;
    bar([mean(lqrS) mean(mlpS)]*100);
    set(gca,'XTickLabel',{'LQR','MLP'}); ylim([0 110]); grid on;
    ylabel('Success rate (%)');
    title('Success rate');

    nexttile;
    if ~isempty(lqrRMSE) && ~isempty(mlpRMSE)
        bar([mean(lqrRMSE) mean(mlpRMSE)]);
        hold on;
        errorbar([1 2],[mean(lqrRMSE) mean(mlpRMSE)],...
            [std(lqrRMSE) std(mlpRMSE)],'k.');
    end
    set(gca,'XTickLabel',{'LQR','MLP'}); grid on;
    ylabel('RMSE (deg)'); title('Angle RMSE (success)');

    nexttile;
    if ~isempty(lqrSet) && ~isempty(mlpSet)
        bar([mean(lqrSet) mean(mlpSet)]);
        hold on;
        errorbar([1 2],[mean(lqrSet) mean(mlpSet)],...
            [std(lqrSet) std(mlpSet)],'k.');
    end
    set(gca,'XTickLabel',{'LQR','MLP'}); grid on;
    ylabel('Settling time (s)'); title('Settling time (success)');

    nexttile;
    bar([mean(lqrX) mean(mlpX)]); grid on;
    set(gca,'XTickLabel',{'LQR','MLP'});
    ylabel('mean max |x| (m)'); title('Maximum cart position');
end

function plotTestDistribution(testMetrics)
    lqrS = testMetrics(:,2)>0.5;  mlpS = testMetrics(:,6)>0.5;
    lqrRMSE = testMetrics(lqrS,4); mlpRMSE = testMetrics(mlpS,8);
    lqrSet  = testMetrics(lqrS,3); mlpSet  = testMetrics(mlpS,7);

    figure('Name','Sebaran test','Color','w','Position',[140 140 900 400]);
    tiledlayout(1,2,'TileSpacing','compact');

    nexttile;
    if ~isempty(lqrRMSE) && ~isempty(mlpRMSE)
        drawBoxManual({lqrRMSE, mlpRMSE},{'LQR','MLP'},'RMSE (deg)',...
            'Sebaran RMSE (trial success)');
    end

    nexttile;
    if ~isempty(lqrSet) && ~isempty(mlpSet)
        drawBoxManual({lqrSet, mlpSet},{'LQR','MLP'},'Settling time (s)',...
            'Sebaran settling time');
    end
end

function drawBoxManual(dataCell, labels, yLabelStr, titleStr)
    % Boxplot manual agar tidak bergantung Statistics Toolbox
    n = numel(dataCell);
    hold on;
    for i = 1:n
        d = dataCell{i};
        d = d(isfinite(d));
        if isempty(d), continue; end
        q = quantileManual(d, [0.25 0.5 0.75]);
        iqr = q(3) - q(1);
        wLo = min(d(d >= q(1) - 1.5*iqr));
        wHi = max(d(d <= q(3) + 1.5*iqr));
        outLo = d(d < q(1) - 1.5*iqr);
        outHi = d(d > q(3) + 1.5*iqr);

        w = 0.35;
        patch([i-w i+w i+w i-w],[q(1) q(1) q(3) q(3)],...
            [0.7 0.85 1.0],'EdgeColor','k','LineWidth',1.2);
        plot([i-w i+w],[q(2) q(2)],'r-','LineWidth',2);
        plot([i i],[q(1) wLo],'k-','LineWidth',1.2);
        plot([i i],[q(3) wHi],'k-','LineWidth',1.2);
        plot([i-w/2 i+w/2],[wLo wLo],'k-','LineWidth',1.2);
        plot([i-w/2 i+w/2],[wHi wHi],'k-','LineWidth',1.2);
        if ~isempty(outLo)
            plot(i*ones(size(outLo)),outLo,'ro','MarkerSize',5,'MarkerFaceColor','r');
        end
        if ~isempty(outHi)
            plot(i*ones(size(outHi)),outHi,'ro','MarkerSize',5,'MarkerFaceColor','r');
        end
    end
    hold off;
    set(gca,'XTick',1:n,'XTickLabel',labels);
    xlim([0.5 n+0.5]);
    grid on;
    ylabel(yLabelStr); title(titleStr);
end

function q = quantileManual(d, p)
    d = sort(d(:));
    n = numel(d);
    q = zeros(size(p));
    for k = 1:numel(p)
        idx = p(k)*(n-1) + 1;
        lo = floor(idx); hi = ceil(idx);
        if lo == hi
            q(k) = d(lo);
        else
            q(k) = d(lo) + (idx-lo)*(d(hi)-d(lo));
        end
    end
end

function plotTestTrajectories(testTrajectories,Ts,nShow,xsafe)
    nShow = min(nShow,size(testTrajectories,1));
    figure('Name','Trajektori trial test','Color','w',...
        'Position',[160 160 1100 800]);
    for j=1:nShow
        Sl = testTrajectories{j,1}; Sm = testTrajectories{j,2};
        t1 = (0:size(Sl,2)-1)*Ts;
        t2 = (0:size(Sm,2)-1)*Ts;

        % Kiri: sudut
        subplot(nShow,2,2*j-1);
        plot(t1,rad2deg(Sl(1,:)),'LineWidth',1.3); hold on;
        plot(t2,rad2deg(Sm(1,:)),'--','LineWidth',1.3);
        yline(2,':'); yline(-2,':'); grid on;
        ylabel('\theta (deg)');
        legend('LQR','MLP','Location','best');
        title(sprintf('Trial test %d - angle',j));

        % Kanan: posisi cart
        subplot(nShow,2,2*j);
        plot(t1,Sl(3,:),'LineWidth',1.3); hold on;
        plot(t2,Sm(3,:),'--','LineWidth',1.3);
        yline(xsafe,':'); yline(-xsafe,':'); grid on;
        ylabel('x (m)');
        legend('LQR','MLP','Location','best');
        title(sprintf('Trial test %d - cart position',j));
    end
    xlabel('t (s)');
end

function plotLocalAnalysis(G,negK,Fzero)
    figure('Name','Analisis lokal MLP','Color','w');
    bar([G; negK]');
    set(gca,'XTickLabel',{'\theta','\omega','x','v'});
    legend('G_{MLP}','-K_{LQR}','Location','best');
    grid on; ylabel('Gain lokal (N per unit state)');
    title(sprintf('Local gradient MLP vs LQR  |  F_{MLP}(0) = %.4f N',Fzero));
end

function plotAngleSweep(net,muX,sigX,muY,sigY,P,Ts,N,Fmax,xsafe,...
        terminateAngle,Kdlqr,successAngle,successWindow)
    angles = [2 4 6 8 10 12 15];
    nA = numel(angles);
    resLQR = zeros(nA,4);
    resMLP = zeros(nA,4);

    fprintf('\n[9.9] Sweep sudut awal (batas kemampuan)...\n');
    for i = 1:nA
        th = deg2rad(angles(i));
        s0 = [th;0;0;0];
        [Sl,Fl] = simulateEpisode(s0,@(s)-Kdlqr*s,P,Ts,N,Fmax,xsafe,...
            terminateAngle,[]);
        [Sm,Fm] = simulateEpisode(s0,@(s)mlpController(net,s,muX,sigX,muY,sigY),...
            P,Ts,N,Fmax,xsafe,terminateAngle,[]);
        ml = episodeMetrics(Sl,Fl,Ts,successAngle,successWindow,xsafe);
        mm = episodeMetrics(Sm,Fm,Ts,successAngle,successWindow,xsafe);
        resLQR(i,:) = [ml.success, ml.rmseDeg, ml.settlingTime, ml.maxAbsX];
        resMLP(i,:) = [mm.success, mm.rmseDeg, mm.settlingTime, mm.maxAbsX];
        fprintf('    angle=%4.1f deg | LQR sukses=%d rmse=%.3f | MLP sukses=%d rmse=%.3f\n',...
            angles(i), ml.success, ml.rmseDeg, mm.success, mm.rmseDeg);
    end

    figure('Name','Sweep sudut awal','Color','w','Position',[180 180 900 650]);
    tiledlayout(2,2,'TileSpacing','compact');

    nexttile;
    plot(angles,resLQR(:,1),'o-','LineWidth',1.5); hold on;
    plot(angles,resMLP(:,1),'s--','LineWidth',1.5);
    grid on; xlabel('|\theta_0| (deg)'); ylabel('Success (0/1)');
    legend('LQR','MLP','Location','best');
    title('Success vs sudut awal'); ylim([-0.1 1.1]);

    nexttile;
    plot(angles,resLQR(:,2),'o-','LineWidth',1.5); hold on;
    plot(angles,resMLP(:,2),'s--','LineWidth',1.5);
    grid on; xlabel('|\theta_0| (deg)'); ylabel('RMSE (deg)');
    legend('LQR','MLP','Location','best');
    title('RMSE vs sudut awal');

    nexttile;
    plot(angles,resLQR(:,3),'o-','LineWidth',1.5); hold on;
    plot(angles,resMLP(:,3),'s--','LineWidth',1.5);
    grid on; xlabel('|\theta_0| (deg)'); ylabel('Settling (s)');
    legend('LQR','MLP','Location','best');
    title('Settling time vs sudut awal');

    nexttile;
    plot(angles,resLQR(:,4),'o-','LineWidth',1.5); hold on;
    plot(angles,resMLP(:,4),'s--','LineWidth',1.5);
    grid on; xlabel('|\theta_0| (deg)'); ylabel('max |x| (m)');
    legend('LQR','MLP','Location','best');
    title('Max |x| vs sudut awal');
end

function animateCartPole(t,SL,SM,xsafe)
    figure('Name','Animasi LQR vs MLP','Color','w');
    for k=1:5:min([numel(t),size(SL,2),size(SM,2)])
        if any(~isfinite(SL(:,k))) || any(~isfinite(SM(:,k))), break; end
        clf;
        for p=1:2
            if p==1, S=SL; ttl='LQR'; else, S=SM; ttl='MLP'; end
            subplot(1,2,p); hold on; grid on; axis equal;
            xlim([-xsafe-0.08,xsafe+0.08]); ylim([-0.08,0.42]);
            plot([-xsafe xsafe],[0 0],'k-','LineWidth',3);
            cartX=S(3,k); th=S(1,k);
            rectangle('Position',[cartX-0.035,0.015,0.07,0.035],...
                'FaceColor',[0.2 0.55 0.85],'Curvature',0.08);
            pivot=[cartX,0.05];
            tip=pivot+[0.32*sin(th),0.32*cos(th)];
            plot([pivot(1) tip(1)],[pivot(2) tip(2)],'r-','LineWidth',3);
            plot(tip(1),tip(2),'ro','MarkerFaceColor','r');
            title(sprintf('%s | t = %.2f s',ttl,t(k)));
            xlabel('Cart position (m)'); ylabel('Height (m)');
        end
        drawnow;
    end
end