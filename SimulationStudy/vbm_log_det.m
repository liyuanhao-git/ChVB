function d=vbm_log_det(sxx)
% Copyright (c) 2024, Yuanhao Li, RIKEN AIP, yuanhao.li@riken.jp
% Log(det(sxx)) for Positive definite matrix
[~,U]=lu(sxx);
eig_val=abs(diag(U));
d=sum(log(eig_val));
end