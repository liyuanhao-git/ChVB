function SourceEst=SourceEstChVb(B,G,ww,nlearn,ThresCon,InvVarCurr0,CorrParam)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% Normalization of the leadfield
StdG=std(reshape(G,size(G,1)*size(G,2),1));
NormedG=G/StdG;

% Retrieve the hyper-parameter for correntropy distribution
hh=CorrParam(1);
eta=CorrParam(2);
clear CorrParam

% Basic information for problem setting
tt=size(B,2);
gamma0=ww*tt/(2*(1-ww));

% Initialization for relevance parameter
InvVarCurr0=gpuArray(InvVarCurr0);
InvVarCurr=InvVarCurr0;

% Convergence flag for free energy computation
FlagCong=0;
GGpu=gpuArray(NormedG);
etaGpu=gpuArray(eta);
hhGpu=gpuArray(hh);
bbGpu=gpuArray(B);
ttGpu=gpuArray(tt);
gamma0Gpu=gpuArray(gamma0);

% Training settings for Fixed-Point method
NumFixPoint=10;
ThresConFixPoint=1e-3;

fprintf('ChVb Training Start!!\n');
% Loop for variational Bayesian method
for ilearn=1:1:nlearn
aaGpu=diag(InvVarCurr);

% FixedPoint optimization for MCC estimation
SourceEst=(GGpu'*GGpu+aaGpu/etaGpu)\(GGpu'*bbGpu);
ObjFunc=gather(hhGpu*sum(sum(exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu)))-0.5*sum(sum(SourceEst.^2.*repmat(InvVarCurr,1,size(SourceEst,2)))));
for iFix=1:NumFixPoint
ExpW=exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu);
clear SourceEst
SourceEst=gpuArray(zeros(size(GGpu,2),tt));
for itt=1:tt
SourceEst(:,itt)=(GGpu'*diag(ExpW(:,itt))*GGpu+aaGpu/etaGpu)\(GGpu'*diag(ExpW(:,itt))*bbGpu(:,itt));
end
clear itt ExpW
ObjFunc=[ObjFunc;gather(hhGpu*sum(sum(exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu)))-0.5*sum(sum(SourceEst.^2.*repmat(InvVarCurr,1,size(SourceEst,2)))))];
if abs((ObjFunc(end)-ObjFunc(end-1))/ObjFunc(end-1))<ThresConFixPoint
    break;
end
end
clear ObjFunc iFix

% Prepare null for expectation of squared source
uuGpu=exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu).*(etaGpu^2*(bbGpu-GGpu*SourceEst).^2/hhGpu-etaGpu);

% Compute the negative Hessian matrix for each sampling
HGpu=gpuArray(zeros(size(SourceEst,1),size(SourceEst,1)));
for itt=1:tt
HGpu=HGpu+(-GGpu'*diag(uuGpu(:,itt))*GGpu+aaGpu);
end
ssGpu=inv(HGpu/ttGpu);
clear aaGpu uuGpu HGpu itt

% A-step for precision estimation
InvVarCurr=(ttGpu*(1-InvVarCurr.*diag(ssGpu))+2*gamma0Gpu)./(sum(SourceEst.^2,2)+2*gamma0Gpu./InvVarCurr0);
clear SourceEst

% FreeEnergy
FreeEnergy=0.5*tt*(vbm_log_det(diag(gather(InvVarCurr)))-vbm_log_det(gather(ssGpu)))+sum(gamma0.*(log(gather(InvVarCurr./InvVarCurr0))-gather(InvVarCurr./InvVarCurr0)+1));
clear ssGpu

if ilearn>1
FreeEnergyChange=abs(FreeEnergy-FreeEnergyOld)/abs(FreeEnergyOld);
fprintf('ChVb-Step:%d/%d,FreeEnergy: %e,FreeEnergyChangePercentage: %e\n',ilearn,nlearn,FreeEnergy,FreeEnergyChange);
clear FreeEnergyOld
else
FreeEnergyChange=0;
end

if ilearn>1 && FreeEnergyChange<ThresCon
    FlagCong=FlagCong+1;
end
FreeEnergyOld=FreeEnergy;
clear FreeEnergy FreeEnergyChange

if FlagCong>=1
    fprintf('ChVb Training End due to Convergence!!\n');
    break;
end
end % End training iteration
if FlagCong<1
fprintf('ChVb Training End due to Iteration Limit!!\n');
end

% Source reconstruction using the final parameters
InvVarCurr=InvVarCurr*StdG^2;
aadetaGpu=diag(InvVarCurr/etaGpu);
GGpu=gpuArray(G);
SourceEst=(GGpu'*GGpu+aadetaGpu)\(GGpu'*bbGpu);
ObjFunc=gather(hhGpu*sum(sum(exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu)))-0.5*sum(sum(SourceEst.^2.*repmat(InvVarCurr,1,size(SourceEst,2)))));
for iFix=1:NumFixPoint
    ExpW=exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu);
    clear SourceEst
    SourceEst=gpuArray(zeros(size(GGpu,2),tt));
    for itt=1:tt
    SourceEst(:,itt)=(GGpu'*diag(ExpW(:,itt))*GGpu+aadetaGpu)\(GGpu'*diag(ExpW(:,itt))*bbGpu(:,itt));
    end
    clear itt ExpW
    ObjFunc=[ObjFunc;gather(hhGpu*sum(sum(exp(-0.5*etaGpu*(bbGpu-GGpu*SourceEst).^2/hhGpu)))-0.5*sum(sum(SourceEst.^2.*repmat(InvVarCurr,1,size(SourceEst,2)))))];
    if abs((ObjFunc(end)-ObjFunc(end-1))/ObjFunc(end-1))<ThresConFixPoint
        break;
    end
end
clear ObjFunc iFix
% Convert back to CPU variables
SourceEst=gather(SourceEst);
end