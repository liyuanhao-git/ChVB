function AggregateScore=EvalAggr(SourceEst,SourceTrue)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% Calculate the aggregate score for the source reconstruction evaluation

% Number of samplings
tt=size(SourceTrue,2);

% Initialization of spatial & temporal correlation
SpatialCorr=0;
TemporalCorr=0;

% Loop for each sampling for spatial correlation
for itt=1:tt
    % Compute the correlation between the spatial map (absolute value)
    CorrTemp=corrcoef(abs(SourceEst(:,itt)),abs(SourceTrue(:,itt)));
    SpatialCorr=SpatialCorr+CorrTemp(2);
    clear CorrTemp
end
clear itt

% Find the index of non-zero source in the true solution
IdxEffTrue=double(sum(abs(SourceTrue),2)~=0);
IdxEffTrue=find(IdxEffTrue~=0);

% Loop for each effective source for temporal correlation
for inn=1:size(IdxEffTrue,1)
    SourceIdxTemp=IdxEffTrue(inn);
    CorrTemp=corrcoef(SourceEst(SourceIdxTemp,:),SourceTrue(SourceIdxTemp,:));
    TemporalCorr=TemporalCorr+CorrTemp(2);
    clear CorrTemp SourceIdxTemp
end
clear inn
AggregateScore=(SpatialCorr/tt+TemporalCorr/size(IdxEffTrue,1))/2;
end