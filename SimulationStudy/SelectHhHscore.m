function hhStar=SelectHhHscore(SampleSet,beta)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% determine the range of candidate hh value
hhMin=100;
hhMax=100;
FlagGaussian=0;

% detect if the optimal value falls in the determined range
while 1
if ComputeGradientHh(SampleSet,beta,hhMin)>0
    hhMin=hhMin*0.1;
else
    break;
end
end

while 1
if ComputeGradientHh(SampleSet,beta,hhMax)<0
    hhMax=hhMax*10;
else
    break;
end
if hhMax>1e10
    FlagGaussian=1;
    break;
end
end

% detect if the optimal value for hh is infinite
switch FlagGaussian
case 1
hhStar=1e10;
case 0
% dichotomy method to find the optimal value
WhileTime=0;
while 1
    if abs(hhMax-hhMin)<0.1
        break;
    end
    if ComputeGradientHh(SampleSet,beta,(hhMin+hhMax)/2)>0
        hhMax=(hhMin+hhMax)/2;
    else
        hhMin=(hhMin+hhMax)/2;
    end
    WhileTime=WhileTime+1;
end
hhStar=(hhMin+hhMax)/2;
end
end

function gg=ComputeGradientHh(e,beta,hh)
    gg=sum(exp(-0.5*beta*e.^2/hh).*(beta^3*e.^4/hh^3-3*beta^2*e.^2/hh^2)+beta^3*e.^4.*exp(-beta*e.^2/hh)/hh^2);
end