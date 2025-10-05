function CorrentropyParameter=SelectHscore(ResidualSet)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% estimate the noise property under the correntropy distribution

ResidualNum=size(ResidualSet,1)*size(ResidualSet,2);
hh=1e4;
hhOld=hh;
for iupdate=1:1000
    % update beta using a fixed hh value
    beta=SelectBetaHscore(reshape(ResidualSet,ResidualNum,1),hh);
    % update hh using a fixed beta value
    hh=SelectHhHscore(reshape(ResidualSet,ResidualNum,1),beta);
    if abs(hhOld-hh)<1e-3
        break;
    else
        hhOld=hh;
    end
end
clear iupdate hhOld ResidualSet
CorrentropyParameter=[hh,beta];
end