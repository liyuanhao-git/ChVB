function betaStar=SelectBetaHscore(SampleSet,hh)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% determine the range of candidate beta value
betaMin=100;
betaMax=1;

% detect if the optimal value falls in the determined range
while 1
if ComputeGradientBeta(SampleSet,betaMin,hh)>0
    betaMin=betaMin*0.5;
else
    break;
end
end

while 1
if ComputeGradientBeta(SampleSet,betaMax,hh)<0
    betaMax=betaMax*2;
else
    break;
end
end

% dichotomy method to find the optimal value
WhileTime=0;
while 1
    if abs(betaMax-betaMin)/mean([abs(betaMax),abs(betaMin)])<1e-10
        break;
    end
    if ComputeGradientBeta(SampleSet,(betaMin+betaMax)/2,hh)>0
        betaMax=(betaMin+betaMax)/2;
    else
        betaMin=(betaMin+betaMax)/2;
    end
    WhileTime=WhileTime+1;
end
betaStar=(betaMin+betaMax)/2;
end

function gg=ComputeGradientBeta(e,beta,hh)
    gg=sum(exp(-beta*e.^2/(2*hh)).*(5*beta*e.^2/hh-e.^4*beta^2/hh^2-2)+exp(-beta*e.^2/hh).*(2*beta*e.^2-e.^4*beta^2/hh));
end