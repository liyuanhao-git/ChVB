% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
clc;
clear;
close all;

Algorithm={'hVB','ChVB'};
ResultAggr=zeros(1,length(Algorithm));
ResuktRMSE=zeros(1,length(Algorithm));

fprintf('Demo Start!!\n');
fprintf('Load Leadfield & Source & Residuals...\n');
% Load the real-world leadfield matrix
load('LeadField.mat','LeadField');
% Load the real-world source activity
load('SourceTrue.mat','SourceTrue');
% Load the real-world reconstruction residuals
load('Residual.mat','ResdAll');

% Prune the less active source activity
NEffective=30;
[~,SourceOrder]=sort(sum(abs(SourceTrue),2),'descend');
SourceTrue(SourceOrder(NEffective+1:end),:)=0;
clear SourceOrder NEffective

% Generation of pure observation signal
MegPure=LeadField*SourceTrue;

% No prior information for the initial relevance parameters
PriorW=1e-10;

% Information for Gaussian noise variance
NoiseFinal=zeros(size(MegPure,1)*size(MegPure,2),1);

% Add the real-world noise
PosChooseRealNoise=randperm(size(ResdAll,1));
PosChooseRealNoise=PosChooseRealNoise(1:size(MegPure,1)*size(MegPure,2));
RealNoise=ResdAll(PosChooseRealNoise);
clear PosChooseRealNoise

% Choose the position to add the real-world noise
PosAddRealNoise=randperm(size(NoiseFinal,1));
PosAddRealNoise=PosAddRealNoise(1:size(MegPure,1)*size(MegPure,2));
NoiseFinal(PosAddRealNoise)=RealNoise;
clear PosAddRealNoise RealNoise

MegData=MegPure+reshape(NoiseFinal,size(MegPure,1),size(MegPure,2));
clear NoiseFinal MegPure ResdAll

% Normalization of the observation
StdMeg=std(reshape(MegData,size(MegData,1)*size(MegData,2),1));
MegData=MegData/StdMeg;

% Load the prior information about the source activation
PriorInfo=ones(size(LeadField,2),1);

% Training settings for Gaussian-model source imaging
NLearn=200;
ThresCon=1e-6;
SourcehVb=SourceEsthVb(MegData,LeadField,PriorW,NLearn,ThresCon,PriorInfo,'FastUpdate');
clear NLearn ThresCon
ResultAggr(1,1)=EvalAggr(SourcehVb*StdMeg,SourceTrue);
ResuktRMSE(1,1)=sqrt(sum(sum((SourcehVb*StdMeg-SourceTrue).^2))/(size(SourceTrue,1)*size(SourceTrue,2)));

% Determine the hyper-parameter for correntropy distribution
fprintf('Score Matching Start!!\n');
ResdhVb=MegData-LeadField*SourcehVb;
CorrParam=SelectHscore(ResdhVb);
fprintf('Score Matching End!!\n');
clear ResdhVb SourcehVb

% Training settings for Correntropy-model source imaging
NLearn=100;
ThresCon=1e-6;
SourceChVB=SourceEstChVb(MegData,LeadField,PriorW,NLearn,ThresCon,PriorInfo,CorrParam);
clear NLearn ThresCon
ResultAggr(1,2)=EvalAggr(SourceChVB*StdMeg,SourceTrue);
ResuktRMSE(1,2)=sqrt(sum(sum((SourceChVB*StdMeg-SourceTrue).^2))/(size(SourceTrue,1)*size(SourceTrue,2)));
clear SourceChVB

% Print performance indicators
fprintf('Print Result...\n');
fprintf('hVb-Aggregate: %f\n',ResultAggr(1,1));
fprintf('hVb-RMSE: %e\n',ResuktRMSE(1,1));
fprintf('ChVb-Aggregate: %f\n',ResultAggr(1,2));
fprintf('ChVb-RMSE: %e\n',ResuktRMSE(1,2));
fprintf('Demo Finish!!\n');