function SourceEst=SourceEsthVb(B,G,ww,nlearn,ThresCon,VarCurr0,UpdMode)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% Normalization of the leadfield
StdG=std(reshape(G,size(G,1)*size(G,2),1));
NormedG=G/StdG;

% Basic information for problem setting
mm=size(G,1);
nn=size(G,2);
tt=size(B,2);
gamma0=ww*tt/(2*(1-ww));
gammap=0.5*tt+gamma0;

% Convert to GPU variables
ttGpu=gpuArray(tt);
mmGpu=gpuArray(mm);
GGpu=gpuArray(NormedG);

% Initialization for relevance parameter
VarCurr=gpuArray(VarCurr0);
gamma0Gpu=gpuArray(gamma0);
gamma0VarCurr0Gpu=gpuArray(gamma0.*VarCurr0);

% MEG covariance
SquareB=gpuArray(B*B');

% Noise precision matrix
NoiseCov=gpuArray(inv(diag(ones(mm,1))));

% Convergence flag for free energy computation
FlagCong=0;

fprintf('hVb Training Start!!\n');
% Loop for variational Bayesian method
for ilearn=1:nlearn
%============ VB E-step -- current estimation ============
invSigmaB=inv(GGpu*diag(VarCurr)*GGpu'+NoiseCov);
GSB=GGpu'*invSigmaB;
MeanSource2=VarCurr.*sum(reshape(sum((GSB*SquareB).*GSB,2),[nn,1]),2);
GainSource=ttGpu*VarCurr.*sum(reshape(sum(GGpu'.*GSB,2),[nn,1]),2);
VarNoise=(sum(sum(NoiseCov.*(invSigmaB*SquareB*invSigmaB)))+sum(MeanSource2))/(mmGpu*ttGpu);
clear invSigmaB GSB

% Computation of free energy for convergence examination
FreeEnergy=-0.5*tt*(vbm_log_det(gather(GGpu*diag(VarCurr)*GGpu'+NoiseCov))+mm*log(gather(VarNoise)))+sum(gamma0.*(log(VarCurr0./gather(VarCurr))-VarCurr0./gather(VarCurr)+1));

%============ VB M-step -- variance update ============
MeanZZAll=0.5*VarCurr.*MeanSource2/VarNoise+gamma0VarCurr0Gpu;
switch UpdMode
case 'NormalUpdate'
VarCurr=(MeanZZAll+0.5*VarCurr.*(tt-GainSource))./gammap;
case 'FastUpdate'
VarCurr=MeanZZAll./(0.5*max(GainSource,eps)+gamma0Gpu);
end
clear MeanSource2 GainSource MeanZZAll

if ilearn>1
FreeEnergyChange=abs(FreeEnergy-FreeEnergyOld)/abs(FreeEnergyOld);
if mod(ilearn,10)==0
fprintf('hVb-Step:%d/%d,FreeEnergy: %e,FreeEnergyChangePercentage: %e\n',ilearn,nlearn,FreeEnergy,FreeEnergyChange);
end
clear FreeEnergyOld
else
FreeEnergyChange=0;
end

if ilearn>1 && FreeEnergyChange<ThresCon
    FlagCong=FlagCong+1;
end
FreeEnergyOld=FreeEnergy;
clear FreeEnergy FreeEnergyChange

if FlagCong>=5
    fprintf('hVb Training End due to Convergence!!\n');
    break;
end
end % End training iteration
if FlagCong<5
fprintf('hVb Training End due to Iteration Limit!!\n');
end

% Convert back to CPU variables
VarCurr=gather(VarCurr);
NoiseCov=gather(NoiseCov);

% Denormalization corresponding to leadfield
VarCurr=VarCurr/StdG^2;
% Source space reconstruction with denormalized parameters
SourceEst=inv(G'*inv(NoiseCov)*G+diag(1./VarCurr))*G'*inv(NoiseCov)*B;
end