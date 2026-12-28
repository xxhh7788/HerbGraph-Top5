function files = herbgraph_final(source)
% HERBGRAPH_FINAL  根据原始课程数据生成报告中三次提交的推荐列表。
%   files = herbgraph_final()
%   files = herbgraph_final('Herb_Recommendation_2026.zip')
%   files = herbgraph_final('Herb_Recommendation_2026')
% 报告按所选三次提交的先后顺序编号。只用训练集的用药标签。
% 函数返回三份 CSV 的路径，输出目录为主函数旁的 results 子目录。
here = fileparts(mfilename('fullpath'));
if nargin<1 || isempty(source), source=''; end
if isa(source,'string'), source=char(source); end
[root,cleanup] = get_root(source,here); %#ok<ASGLU>
[X,Y,tr,te,B] = read_data(root);
H = read_vectors(fullfile(root,'features','herb_bge.npz'),size(Y,2));
B = unit_rows(B-mean(B,1));
H = unit_rows(H);
H = unit_rows(H-mean(H,1));
G.B = B*B.';
G.H = H*H.';
G.R = precision_kernel(G.B,zeros(size(G.B)),1.5,0);
[G.topic,G.members] = topic_gram(size(X,2));
G.topicR = precision_kernel(G.B,G.topic,.90,3.50);
Z = X(tr,:); T = Y(tr,:); Q = X(te,:);

% 第一版。加权岭回归与余弦近邻，按整批症状频率校正。
P = 15*blkdiag(G.R,diag([1,1,0]));
first = ridge_neighbors(Z,T,Q,P,1);

% 第二版。以症状和中药的双侧图正则约束回归，融合症状对及语义分组。
% 同一次拟合还会产生语义修正后的候选，用于第三版的候选配对。
[second,adjusted] = graph_lists(Z,T,Q,G,tr);

% 第三版。保留两张列表共同选中的药，按排名配对其余中药。
% 先按特征分层排序。系统抽样保留约 49% 的原候选，其余取修正候选。
pairs = candidates(Q,second,adjusted);
m = size(pairs,1);
keep = allocate(m,round(.49*m));
third = combine(second,pairs,~keep);

folder = fullfile(here,'results');
if ~exist(folder,'dir'), mkdir(folder); end
predictions = {first, second, third};
files = cell(3,1);
for j=1:3
    files{j}=fullfile(folder,sprintf('HerbGraph_%d.csv',j));
    write_predictions(files{j},te-1,predictions{j}-1,size(Y,2));
    fprintf('已写入 %s（%d 条）。\n',files{j},numel(te));
end
end

function top = ridge_neighbors(X,Y,Q,P,strength)
% 仅使用 X 和 Q 的症状频数及训练标签 Y，保留 Q 的实际重复次数。
scale = shift_factor(X,Y,Q,strength);
[Q,~,restore] = unique(full(logical(Q)),'rows');
Q = sparse(double(Q));
L = full(sum(X,2));
Lq = full(sum(Q,2));
F = 2./(5+full(sum(Y,2)));
Xn = spdiags(L.^(-0.5),0,numel(L),numel(L))*X;
Qn = spdiags(Lq.^(-0.5),0,numel(Lq),numel(Lq))*Q;

% 完全相同的症状和用药组合出现次数越多，每次在拟合中的权重越小。
g = set_id([X Y]);
copies = accumarray(g,1);
u = double(copies(g)).^(-0.45);
u = u/mean(u);
D = spdiags(u,0,numel(u),numel(u));
% 适度减小处方长度对训练目标的影响，实际评价仍使用官方完整分母。
w = F.^0.35;
T = spdiags(w/mean(w),0,numel(w),numel(w))*Y;
A = design(X,L,0.35);
V = design(Q,Lq,0.35);
coef = (full(A.'*(D*A))+P)\full(A.'*(D*T));
S = full(V*coef);

top = zeros(size(Q,1),5);
for i=1:192:size(Q,1)
    rows = i:min(i+191,size(Q,1));
    sim = Qn(rows,:)*Xn.';
    W = (sim.^16)*D;
    near = (full(W*T)+0.35*S(rows,:))./(full(sum(W,2))+0.35);
    scores = (0.70*S(rows,:)+0.30*near).*scale;
    top(rows,:) = select5(scores);
end
top = top(restore,:);
end

function scale = shift_factor(X,Y,Q,strength)
% 先对齐两批处方的样本量，再衡量各症状出现频率的变化。
n = size(X,1);
f = full(sum(X,1)).';
t = full(sum(Q,1)).'*(n/size(Q,1));
p = full(sum(Y,1)).';
% 中心化的症状与药品共现矩阵，去除仅由边际频次产生的部分。
H = full(X.'*Y)-f*p.'/n;
H = (H./sqrt(f+25))./sqrt(p.'+100);
v = (t-f)./sqrt(f+25);
% 带正则化的最小二乘拟合。给低频症状和药品加平滑项。
b1 = H.'*((H*H.'+0.5*eye(numel(f)))\v);
b1 = 3*b1./sqrt(p+100);
% 第二种估计按症状对数频率比求训练处方的平均变化量。
d = log((t+25)./(f+25));
r = (X*d)./full(sum(X,2));
b2 = 4*(Y.'*(r-mean(r)))./(p+80);
% 限制两项校正的范围，降低稀有症状造成的波动。
b1 = min(0.4,max(-0.4,b1));
b2 = min(0.4,max(-0.4,b2));
scale = exp(strength*(0.8*b1+0.2*b2)).';
end

function edges=candidates(Q,A,B)
% 对每条记录保留两个模型的交集，余下的候选分别按各自模型内的排名配对。
% 用症状数、分歧数、重复度、药品对和症状组进行分层，不使用测试标签。
n=size(A,1); ns=full(sum(Q,2));
xa=true(n,5); xb=true(n,5);
for j=1:5
    xa(:,j)=~any(A(:,j)==B,2);
    xb(:,j)=~any(B(:,j)==A,2);
end
[c,i]=find(xa.'); [d,r]=find(xb.');
assert(isequal(i,r));
m=numel(i);
if m==0, edges=zeros(0,3); return; end
ia=sub2ind([n,5],i,c); ib=sub2ind([n,5],i,d);
cnt=sum(xa,2); ord=cumsum(xa,2); ord=ord(ia);
id=set_id(Q); freq=accumarray(id,1);
% Park-Miller 伪随机序列仅用来在各层中打破并列，跨平台可复算。
seed=20261217;
key=zeros(m+5*max(id),1);
for j=1:numel(key)
    seed=mod(48271*seed,2147483647); key(j)=seed;
end
grp=key(m+5*(id(i)-1)+ord);
M=[min(4,ns(i)),cnt(i),floor(log2(freq(id(i)))),A(ia),B(ib),grp,key(1:m)];
[~,ix]=sortrows(M);
edges=[i(ix),c(ix),B(ib(ix))];
end

function pred=combine(A,E,take)
pred=A;
idx=sub2ind(size(A),E(take,1),E(take,2));
pred(idx)=E(take,3);
assert(all(all(diff(sort(pred,2),1,2)>0)),'候选合并出错。');
end

function chosen=allocate(n,k)
% 固定相位的系统抽样。任一连续分层中，选中数和按比例计算的数量相差小于 1。
if n==0, chosen=false(0,1); return; end
phase=mod(1000003,n);
chosen=diff(floor(((0:n).'*k+phase)/n))==1;
assert(sum(chosen)==k);
end

function A=unit_rows(A)
A=A./max(sqrt(sum(A.^2,2)),eps);
end

function P=precision_kernel(semantic,graph,t,r)
% 名称相似度、经平滑的共现相关矩阵均半正定，单位阵保证正定。
I=eye(size(semantic,1));
K=(I+t*semantic+r*graph)/(1+t+r);
P=K\I;
P=(P+P.')/2;
end

function R=association(X,w,smooth)
d=full(X.'*w);
C=full(X.'*(diagsp(w)*X))-d*d.'/sum(w);
sigma=sqrt(max(diag(C),0)+smooth);
R=C./(sigma*sigma.');
end

function D=diagsp(x)
D=spdiags(x(:),0,numel(x),numel(x));
end

function [u,T]=targets(Y,copies,F,alpha,beta)
% 拟合时减轻重复样本的影响。F 是每命中一味药对该条 F1@5 的贡献。
u=copies.^(-alpha);
u=u/mean(u);
w=F.^beta;
T=diagsp(u.*(w/mean(w)))*Y;
end

function S=linear_branch(A,D,P,u,T,lambda)
M=full(A.'*(diagsp(u)*A))+lambda*blkdiag(P,diag([1,1,0]));
S=D*(M\full(A.'*T));
end

function [primary,adjusted]=graph_lists(X,Y,queries,G,orig)
% 压缩重复的查询只用于提速。漂移量先按完整批次计算，保留真实频次。
f=full(sum(X,1)).';
fq=full(sum(queries,1)).'*(size(X,1)/size(queries,1));
ratio=log((fq+10)./(f+10));
[Q,~,back]=unique(full(logical(queries)),'rows');
Q=sparse(double(Q));
L=full(sum(X,2)); Lq=full(sum(Q,2));
F=2./(5+full(sum(Y,2)));
rx=set_id([X Y]); nc=accumarray(rx,1); copies=nc(rx);
g=set_id([X;Q]);
ct=accumarray(g(1:size(X,1)),1,[max(g) 1]);
support=ct(g(size(X,1)+1:end));
multi=Lq>1;
Xn=diagsp(L.^(-.5))*X; Qn=diagsp(Lq.^(-.5))*Q;
A=design(X,L,.40); D=design(Q,Lq,.40);
% 拟合图逻辑回归及单症状分支。
[ug,Tg]=targets(Y,copies,F,.40,.50);
S0=graph_logistic(X,Y,Q,L,Lq,ug,Tg,G,false);
[u1,T1]=targets(Y,copies,F,.70,.40);

S1=.50*S0+.50*linear_branch(A,D,G.R,u1,T1,13);

base=S1;

base(~multi,:)=neighbors(Xn,Qn(~multi,:),L,Lq(~multi),u1,T1,S1(~multi,:),16,0,.12,2);
seen=double(support(multi)>0);
mix=.22+.07*seen; prior=.05+.20*seen;
b=training_bias(Y,orig);
scale=exp(min(.25,max(-.25,1.25*b)));

% 1. 在训练编号的两个错位窗口内识别集中重复的症状与药品关联。
%    记录本身的复本数和局部边权分别处理，训练处方没有被删除。
[u,T]=targets(Y,copies,F,.60,.65);
edge=local_edges(Y,orig,g(1:size(X,1)),rx);
T=T.*edge;
M=.48*S0+.52*linear_branch(A,D,G.R,u,T,13);
M=neighbors(Xn,Qn(multi,:),L,Lq(multi),u,T,M(multi,:),14,.7,mix,prior).*scale;
% 2. 显式学习同时出现的症状对。匹配完整症状集合越少，症状对分支权重越大。
[up,Tp]=targets(Y,copies,F,.60,.58);
[main,inter]=pair_kernel(X,Q,L,Lq,up,Tp,G.R);
P=.54*S0+.46*main+.76*inter;
P=P(multi,:).*exp(min(.25,max(-.25,.55*b)));
base(multi,:)=M+(.65./(1+support(multi))).*(P-M);
% 3. 语义分组为症状侧增加特征。用加入分组前后的预测差修正模型。
[us,Ts]=targets(Y,copies,F,.65,.46);
Sg=graph_logistic(X,Y,Q,L,Lq,us,Ts,G,true);
[ur,Tr]=targets(Y,copies,F,.60,.65);
Ar=design(X,L,.34); Dr=design(Q,Lq,.34);
diffR=linear_branch(Ar,Dr,G.topicR,ur,Tr,15)-linear_branch(Ar,Dr,G.R,ur,Tr,15);
score=base+.30*(Sg-S0)+.25*diffR;
% 4. 只对频率上升较大的多症状记录启用重加权拟合，最多占 35%。
%    这里的额外输入仅为整批查询的症状频数，未读取任何测试药品。
gate=.35*min(1,(Q*max(ratio-.65,0))./(.65*Lq.^.35));
gate(~multi)=0;
sel=gate>0;

if any(sel)
    h=sample_shift(X,Y,L,ratio);
    [ut,Tt]=targets(Y,copies,F,.70,.40);
    a=exp(min(3,max(-2.6,1.5*h)));
    a=a/mean(a.*ut);
    ut=ut.*a; Tt=diagsp(a)*Tt;
    alt=linear_branch(design(X,L,.36),design(Q(sel,:),Lq(sel),.36),G.R,ut,Tt,22);
    ok=double(support(sel)>0);
    alt=neighbors(Xn,Qn(sel,:),L,Lq(sel),ut,Tt,alt,14,.60,.22-.12*ok,.15+.60*ok);
    score(sel,:)=score(sel,:)+gate(sel).*(alt-score(sel,:));
end
% 将压缩的查询索引还原成原始行序，再按相同的顺序配对两路推荐列表。
primary=select5(score);
primary=primary(back,:);
score=adjust_semantics(X,Y,queries,Q,Lq,support,back,ratio,G,score,orig);
adjusted=select5(score);
adjusted=adjusted(back,:);
end

function score=neighbors(Xn,Qn,L,Lq,u,T,base,pow,decay,mix,prior)
% 稀疏余弦近邻。训练邻居比查询短时，按缺少的症状数衰减。
score=base;
if isscalar(mix), mix=repmat(mix,size(Qn,1),1); end
if isscalar(prior), prior=repmat(prior,size(Qn,1),1); end
for i=1:192:size(Qn,1)
    idx=(i:min(i+191,size(Qn,1))).';
    [row,col,v]=find(Qn(idx,:)*Xn.');
    % 仅余一行时 find 可能返回行向量，统一成列以避免隐式扩展。
    row=row(:); col=col(:); v=v(:);
    qlen=Lq(idx(row));
    v=v.^pow.*exp(-decay*max(qlen(:)-L(col),0));
    W=sparse(row,col,v,numel(idx),size(Xn,1));
    mass=full(W*u);
    delta=full(W*T)-mass.*base(idx,:);
    score(idx,:)=base(idx,:)+mix(idx).*delta./(mass+prior(idx));
end
end

function E=local_edges(Y,orig,sym,rx)
[row,col]=find(Y);
c1=block_count(sym(row),col,orig(row)-1,85,size(Y,2));
c2=block_count(rx(row),col,orig(row)-1,72,size(Y,2));
E=sparse(row,col,min(1,c2./c1).^.40,size(Y,1),size(Y,2));
end

function count=block_count(group,item,idx,width,m)
count=zeros(size(group));
for offset=[0 floor(width/2)]
    code=(group*m+item)*40000+floor((idx+offset)/width);
    [~,~,g]=unique(code);
    q=accumarray(g,1);
    count=count+.5*q(g);
end
end

function [main,interaction]=pair_kernel(X,Q,L,Lq,u,T,P)
% 显式的二阶特征为所有无序症状对。核技巧避免创建巨大而稀疏的特征表。
% 两条记录的共同症状数为 k 时，共享的无序症状对恰有 k(k-1)/2 个。
g=set_id(X);
first=accumarray(g,(1:numel(g)).',[],@min);
mass=accumarray(g,u);
J=sparse(g,(1:numel(g)).',1,numel(first),numel(g));
Z=full(J*T)./mass;
A=design(X(first,:),L(first),.40); D=design(Q,Lq,.40);
use=L(first)>1;
Xa=X(first(use),:); La=L(first(use));
K=.15*pair_gram(Xa,Xa,La,La)+diagsp(1./mass(use));
V=.15*pair_gram(Q,Xa,Lq,La);
% 只对多症状部分分解正定矩阵。单症状不含任何二阶特征。
R=chol(full(K));
At=full(A).*mass;
At(use,:)=R\(R.'\full(A(use,:)));
Gm=full(A.'*At);
C=((Gm+Gm.')/2+12*blkdiag(P,diag([1,1,0])))\(At.'*Z);
main=D*C;
residual=Z(use,:)-A(use,:)*C;
interaction=V*(R\(R.'\residual));
end

function K=pair_gram(A,B,na,nb)
[i,j,k]=find(A*B.');
i=i(:); j=j(:); k=k(:);
keep=k>=2;
i=i(keep); j=j(keep); k=k(keep);
wa=max(1,na.*(na-1)/2).^.25; wb=max(1,nb.*(nb-1)/2).^.25;
K=sparse(i,j,(k.*(k-1)/2)./(wa(i).*wb(j)),size(A,1),size(B,1));
end

function h=sample_shift(X,Y,L,ratio)
% 从症状频率变化和训练中低频药品的共现关系估计训练样本权重。
% 先去除处方长度造成的系统差异，每项标准化再合成。仅用于额外分支。
sz=full(sum(Y,2)); pop=full(sum(Y,1)).';
t=min(2,(X*max(ratio-.24,0))./(L.^.28));
V=[design(X,L,.50) sparse([log(sz),double(sz==1),sz])];
e=t-V*((full(V.'*V)+90*eye(size(V,2)))\(V.'*t));
rare=min(3,max(0,log(50./(pop+1))));
zr=Y*rare;
[row,col]=find(Y);
rx=min(3,zr(row)-rare(col));
bins=accumarray(sz(row),rx,[],@mean);
r7=accumarray(col,rx-bins(sz(row)),[numel(pop),1])./(pop+65);
r1=(Y.'*standardize1(e,1e-6))./(pop+60);
r5=(Y.'*standardize1(min(t,.9).*min(.7+zr,3),1e-6))./(pop+60);
h=.48*project_context(Y,sz,pop,r5)+.28*project_context(Y,sz,pop,r1) ...
    +.45*project_context(Y,sz,pop,r7)+.25*standardize1(t,.001);
end

function out=project_context(Y,sz,pop,vec)
vec=vec-(pop.'*vec)/sum(pop);
w=(Y*vec)./sqrt(sz);
avg=accumarray(sz,w,[],@mean);
w=w-avg(sz);
out=w/max(std(w,1),1e-8);
end

function z=standardize1(v,lo)
z=(v-mean(v))/max(std(v,1),lo);
end

function pred=graph_logistic(X,Y,Q,L,Lq,u,T,G,topicMode)
% 使用带双侧图正则的多标签逻辑回归。
% 损失为按处方与药品加权的 BCE，加上 lambda/2 * tr(C' Ps C Ph)。
% Ps 结合症状名称和症状共现，Ph 结合药品名称和药品共现。
% 先给全部药品计算线性分数。对支持数不少于 35 的药品拟合图模型。
if topicMode, power=.36; steps=20; else, power=.25; steps=24; end
A=design(X,L,power); D=design(Q,Lq,power);
pred=linear_branch(A,D,G.R,u,T,13);
use=full(sum(Y,1))>=35;
if ~any(use), return; end
Ps=precision_kernel(G.B,association(X,u,15),1.40,.30);
if topicMode
    I=eye(size(Ps));
    K=(Ps\I+.5*G.topic)/1.5;
    Ps=K\I; Ps=(Ps+Ps.')/2;
end
Ph=precision_kernel(G.H(use,use),association(Y(:,use),u,40),.06,.28);
Ps=blkdiag(Ps,diag([1,1,0]));
% 相同症状的正例质量与总质量可以分别相加，与逐条计算梯度等价。
g=set_id(X);
first=accumarray(g,(1:numel(g)).',[],@min);
J=sparse(g,1:numel(g),1,max(g),numel(g));
A=A(first,:);
mass=full(J*(full(sum(T,2))./full(sum(Y,2))));
hits=full(J*T(:,use));
p=(.1+sum(hits,1))/(sum(mass)+.2);
scale=(p.*(1-p)).^.60;
C=zeros(size(A,2),numel(p));
C(end,:)=log(p./(1-p));
lambda=8;
% 固定正定矩阵只分解一次。每轮按列调节步长并限制单轮 logit 变化。
R=chol(full(A.'*(diagsp(mass)*A))+lambda*Ps);
for it=1:steps
    prob=1./(1+exp(-(A*C)));
    grad=(A.'*(mass.*prob-hits))./scale+lambda*(Ps*C)*Ph;
    step=R\(R.'\grad);
    delta=A*step;
    curv=sum(mass.*prob.*(1-prob).*delta.^2,1)./scale+lambda*sum(step.*(Ps*step),1);
    rate=.72*sum(step.*grad,1)./max(1e-15,curv);
    limit=1.2./max(1e-9,max(abs(delta),[],1));
    C=C-step.*min(3,min(limit,rate));
end
pred(:,use)=1./(1+exp(-(D*C)));
end

function b=training_bias(Y,orig)
% 训练记录在相邻编号中存在集中重复。比较每味药在局部窗口和全局的频率。
% 局部窗口只含训练集中的记录。测试编号完全不参与本步骤。
n=size(Y,1); p=full(sum(Y,1)).';
assert(all(diff(orig)>0),'请按训练记录原始顺序拟合。');
offset=-25:25;
[ok,pos]=ismember(orig(:)+offset,orig(:));
[r,c]=find(ok);
near=sparse(r,pos(sub2ind(size(pos),r,c)),1,n,n);
m=full(sum(near,2))-1;
nb=near*Y;
[i,j]=find(Y);
y0=full(nb(sub2ind(size(nb),i,j)))-1;
expected=m(i).*p(j)/n;
excess=(y0-expected-1.3*sqrt(expected+2))./max(m(i),1);
burst=accumarray(j,min(.95,max(0,excess)),[numel(p),1])./(p+25);
% 相同药品集合只出现一次的处方比例，作为另一项稳定性信息。
g=set_id(Y); freq=accumarray(g,1);
flag=double(freq(g)==1);
diversity=full(Y.'*((flag-mean(flag))/max(std(flag,1),eps)))./(p+40);
bias=-1.60*burst+.44*diversity;
b=bias.';
end

function A = design(X,L,power)
Z = spdiags(L.^(-power),0,numel(L),numel(L))*X;
A = [Z sparse([log(L),double(L>1),ones(size(L))])];
end

function id = set_id(A)
% 对每行非零列号升序编码。0 仅用于填充，数据编号 0 已转成下标 1。
cnt = full(sum(A~=0,2));
[col,row] = find(A.');
offset = cumsum(cnt)-cnt;
k = (1:numel(row)).'-offset(row);
code = zeros(size(A,1),max(cnt),'uint16');
code(sub2ind(size(code),row,k)) = uint16(col);
[~,~,id] = unique(code,'rows');
end

function [T,members]=topic_gram(n)
% 根据课程症状词表，由语言模型按名称含义编制的 59 个可重叠症状组。
% 下列是词表中从 0 开始的症状 ID，未指定任何药品或测试用户。
groups={
    [96 2 175 371 225 126 50]; % 腹泻、大便溏、小儿腹泻、大便失禁、大便脓血、里急后重、肠鸣
    [145 24 11 164 193 60 218 184 50]; % 胃痛、腹痛、腹满、小儿腹痛、少腹痛、腹冷、腹中痞块、心下痞、肠鸣
    [22 355 21 30 124 129]; % 食欲不振、小儿厌食、积滞、疳积、小儿痞块、消瘦
    [26 145 121 123 184 140 20 101 11]; % 吞酸、胃痛、嗳气、嘈杂、心下痞、反胃、噎膈、呃逆、腹满
    [31 133 147 39 110 140 161 113]; % 呕吐、小儿呕吐、妊娠呕吐、恶心、干呕、反胃、上吐下泻、多唾
    [161 96 60 24 31]; % 上吐下泻、腹泻、腹冷、腹痛、呕吐
    [45 316]; % 大便秘结、大便艰难
    [36 196 280 333 94 377 306 126]; % 便血、大便下血、肛裂、肛漏、脱肛、肛门疼痛、肛门瘙痒、里急后重
    [3 78 223 34 278 372 350 367 232]; % 小便不利、小便不通、妊娠小便不通、浮肿、产后浮肿、小儿浮肿、腿肿痛、单腹胀大、胎水肿满
    [139 220 258 239 116 3 314]; % 小便黄赤、小便浑浊、尿痛、尿脓、尿血、小便不利、妊娠尿血
    [122 285 266 334 146 327 273]; % 遗尿、小儿遗尿、小便失禁、尿后余沥、小便频数、夜间多尿、小便清长
    [100 171 111 41 194 12 9]; % 心悸、心下悸、胸闷、胸痛、憋气、短气、心烦
    [41 111 27 143 331 290]; % 胸痛、胸闷、胁痛、背痛、产后胁痛、善太息
    [100 72 131 136 165 9 132]; % 心悸、健忘、多梦、不寐、善惊、心烦、善恐
    [72 342 136 131 345 9 90 185 228 323]; % 健忘、痴呆、不寐、多梦、妄想、心烦、烦躁、脏躁、善悲、独语
    [71 332 342 345 55 48 172 109]; % 发狂、发癫、痴呆、妄想、痫、神昏、言语错乱、谵语
    [55 10 29 57 234 18 56 262 7 64 374 17]; % 痫、慢惊、急惊、口噤、四肢抽搐、角弓反张、四肢强直、产后发痉、四肢拘急、项强、小儿抽动、弄舌
    [29 10 204 176 165 374]; % 急惊、慢惊、小儿发热、小儿啼哭、善惊、小儿抽动
    [134 63 304 160 138 303 238 207 57 48]; % 半身不遂、瘫痪、半身麻木、四肢麻木、舌强、失语、舌麻、手舞足蹈、口噤、神昏
    [200 162 297 374 234 7 207]; % 手颤、足颤、头摇、小儿抽动、四肢抽搐、四肢拘急、手舞足蹈
    [14 149 221 283 97 295 64 163 173 309]; % 头痛、偏头痛、头胀、头目胀痛、头重、面痛、项强、头冷、头热、妊娠头痛
    [32 35 287 368 237 248 97 221]; % 头晕、头昏、产后眩晕、妊娠眩晕、晕厥、脑鸣、头重、头胀
    [32 72 131 35 100 40]; % 头晕、健忘、多梦、头昏、心悸、目昏
    [14 15 288 76 13 105 16 187 68]; % 头痛、鼻塞、鼻流涕、恶寒、恶风、恶寒发热、咳嗽、喷嚏、身痛
    [15 288 187 231 347 85 286 370]; % 鼻塞、鼻流涕、喷嚏、鼻痒、鼻臭、鼻干、鼻痛、鼻肿
    [42 92 319 112 322 198 141]; % 牙痛、牙龈肿痛、牙龈出血、牙龈溃烂、牙齿浮动、啮齿、口臭
    [214 148 58 199 219 91 135 259 233 174 59]; % 口中生疮、小儿口疮、小儿鹅口、舌疮、舌痛、舌肿、舌裂、舌上出血、唇肿、小儿木舌、小儿重舌
    [4 84 293 330 153 28]; % 咽喉痛、咽肿、喉痒、咽喉白腐、声音嘶哑、咽干
    [16 86 46 346 249 144 360 120 293]; % 咳嗽、咳痰、气喘、哮鸣、顿咳、妊娠咳嗽、喉中痰鸣、咳血、喉痒
    [46 12 82 346 16 343 194 111]; % 气喘、短气、少气、哮鸣、咳嗽、鼻翼煽动、憋气、胸闷
    [28 23 104 85 351 103 135]; % 咽干、口渴、舌干、鼻干、口唇焦裂、口苦、舌裂
    [19 53 65 229 23 28 95 129 115]; % 潮热、盗汗、五心烦热、低热、口渴、咽干、足热、消瘦、但热不寒
    [105 66 79 76 51 83 99 68]; % 恶寒发热、壮热、麻疹、恶寒、寒热往来、寒战、无汗、身痛
    [76 108 81 60 188 83 163 151 291]; % 恶寒、畏寒、手足厥冷、腹冷、背冷、寒战、头冷、腰冷、身热肢寒
    [53 33 158 125 363 344]; % 盗汗、自汗、黄汗、头汗、小儿多汗、绝汗
    [169 82 12 33 252 340 261]; % 疲乏、少气、短气、自汗、面色白、口唇淡白、嗜睡
    [89 130 150 151 107 152 349]; % 腰痛、腰膝无力、腰脊痛、腰冷、腰重、产后腰痛、足跟痛
    [70 208 74 75 230 358 143 157 68 350 69]; % 骨痛、关节疼痛、臂痛、足痛、膝肿痛、肩痛、背痛、四肢疼痛、身痛、腿肿痛、转筋
    [160 208 157 304 7 70 130 69]; % 四肢麻木、关节疼痛、四肢疼痛、半身麻木、四肢拘急、骨痛、腰膝无力、转筋
    [182 365 336 62]; % 血精、不射精、精液清冷、不孕
    [62 80 315 366 242 310 335 296]; % 不孕、闭经、月经过少、经行先后无定期、经行腹痛、妇人腹痛、经行身痛、妇人阴冷
    [37 114 118 224 375 378 305 277]; % 崩漏、崩中、漏下、月经过多、经期延长、经间期出血、交接出血、产后血崩
    [38 61 205 339 202 137 52 278 179]; % 白带、赤白带、五色带、黄带、阴痒、阴疮、阴挺、产后浮肿、阴痛
    [5 128 93 274 314]; % 胎动不安、滑胎、胎漏、胎萎不长、妊娠尿血
    [6 127 253 318 338]; % 难产、胞衣不下、胎死不下、过期不产、胎位不正
    [170 257 212 209 197 152 331 277]; % 恶露不下、恶露不断、产后腹痛、产后发热、产后身痛、产后腰痛、产后胁痛、产后血崩
    [341 383 379 264 142]; % 乳房胀痛、乳房肿块、乳房红肿、乳汁不行、乳头破裂
    [0 1 240 206 383 67]; % 瘰疬、无名肿毒、痰核流注、皮肤结节、乳房肿块、痄腮
    [1 106 47 137 321 192]; % 无名肿毒、臁疮、丹毒、阴疮、皮肤糜烂、小儿丹毒
    [49 181 289 362 202 306 256 320 215]; % 湿疮、皮肤瘙痒、头面瘙痒、皮肤肥厚、阴痒、肛门瘙痒、皮肤皲裂、皮肤甲错、天疱疮
    [177 47 254 88 376 328 244 325 79 245]; % 带状疱疹、丹毒、痱子、粉刺、皮肤红斑、皮肤紫斑、红疹、小儿水痘、麻疹、发癍
    [155 156 352 312]; % 须发早白、脱发、毛发脱落、头白秃
    [44 226 195 191 282 248]; % 耳聋、耳痛、耳痒、耳内流脓、耳衄、脑鸣
    [25 54 120 36 116 282 319 328]; % 鼻衄、吐血、咳血、便血、尿血、耳衄、牙龈出血、皮肤紫斑
    [40 217 211 180 178 267 359 354 329 294]; % 目昏、近视、远视、目干涩、白内障、夜盲、暴盲、视瞻昏渺、目羞明、云雾移睛
    [8 263 180 201 337 235 154 102 117 353 241]; % 流泪、目痒、目干涩、针眼、白睛红赤、漏睛、赤脉传睛、拳毛倒睫、胬肉攀睛、睑弦赤烂、抱轮红
    [104 302 260 222 272 103]; % 舌干、舌红绛、舌苔黄、舌苔黄腻、舌生芒刺、口苦
    [98 213 299 348 168 381]; % 舌苔白、舌苔白腻、舌淡白、舌胖、口淡、口腻
    [269 265 183 268 227]; % 脐疮、脐漏、脐湿、脐出血、小儿脐突
};
Z=zeros(n,numel(groups));
for j=1:numel(groups), Z(groups{j}+1,j)=1; end
members=Z;
Z=unit_rows(Z);
T=Z*Z.';
end

function score=adjust_semantics(X,Y,queries,Q,Lq,counts,back,ratio,G,score,orig)
% 将整个查询批次用于无标签频率估计，同一组症状总是得到相同的预测。
% 单症状分支。Z 表示症状在 59 个语义组中的成员关系，H1/H2 表示药品的两级特征。
single=(Lq==1);
[H1,H2,Zc,C1,C2]=lexical_features(size(X,2),size(Y,2));
Z=G.members;
soft=normalize_mass(Q(single,:)*normalize_mass(Z))*(H1+.65*H2);
% 每味药在训练集中更常见于高频还是低频症状组合。只读取当前训练部分。
id=set_id(X); cnt=accumarray(id,1);
pop=full(sum(Y,1)).';
typ=(Y.'*log(1+cnt(id)))./(pop+40);
tilt=pop_standardize(typ,pop);
score(single,:)=score(single,:).*(1+.30*soft).*exp(.05*tilt.');
% 多症状分支。对局部集中出现的药品做小幅修正。
burst=burst_rate(Y,orig,pop);
relief=pop_standardize(burst,pop);
score(~single,:)=score(~single,:).*exp(min(.25,max(-.25,.03*relief.')));

% 批次差异。考虑单个症状、无序症状对和完整症状集合三个尺度。
scale=size(X,1)/size(queries,1);
nt=full(X.'*X); nq=full(queries.'*queries)*scale;
dr=log((nq+10)./(nt+10)); dr(1:size(dr,1)+1:end)=0;
pairs=max(1,Lq.*(Lq-1)/2);
v1=(Q*max(0,ratio-.45))./(.90*Lq.^.35);
v2=within_pairs(Q,max(0,dr-.53))./(.85*pairs.^.70);
whole=max(0,log((scale*accumarray(back,1)+10)./(counts+10))-.45);
w0=min(1,.68*min(1,v1+.62*v2)+.32*whole);
% 针对共同出现次数偏低的症状对，用平滑计数和样本量缩小不可靠的变化。
r2=log((nq+12)./(nt+12)); r2(1:size(r2,1)+1:end)=0;
joint=min(1,max(0,(r2-.50)/.60)).*sqrt(nq./(nq+14));
w1=min(1,within_pairs(Q,joint)./(pairs.^.55));
wt=max(w0,.85*w1).^2;

% 语义得分。优先考虑被多个症状共同激活的组，额外 18 组用于组合上下文。
% 主分组完全未覆盖的输入也可使用上下文特征。均无覆盖时，该项为零。
J=Q*Z;
A=normalize_mass(J.^1.95)*(H1+.50*H2);
C=Q*Zc;
Jc=(C.*max(0,C-1)/2).^1.60;
miss=(sum(J,2)==0); Jc(miss,:)=C(miss,:);
has=(sum(Jc,2)>0);
B=normalize_mass(Jc)*(C1+.43*C2);
mix=.75*double(has);
score=score+.18*wt.*((1-mix).*A+2*mix.*B);
end

function v=within_pairs(Q,R)
% 对称矩阵 R 的对角线为零，除以 2 使每对不同症状只计一次。
v=.5*full(sum(Q.*(Q*R),2));
end

function V=normalize_mass(V)
V=V./max(1,sum(V,2));
end

function h=pop_standardize(v,p)
m=(p.'*v)/sum(p);
s=sqrt(max(0,(p.'*(v.^2))/sum(p)-m*m));
h=(v-m)/max(s,1e-10);
end

function h=burst_rate(Y,orig,p)
% 同一药品在前后各 22 条训练编号中的额外出现比例。剔除本行及非训练编号。
n=size(Y,1);
[ok,j]=ismember(orig(:)+(-22:22),orig(:));
[r,c]=find(ok);
W=sparse(r,j(sub2ind(size(j),r,c)),1,n,n);
nb=W*Y; total=full(sum(W,2))-1;
[i,k]=find(Y);
obs=full(nb(sub2ind(size(nb),i,k)))-1;
rate=p(k)/n;
mu=total(i).*rate;
excess=max(0,obs-mu);
confidence=min(1,max(0,excess./sqrt(mu.*(1-rate)+1)-1.65)/3);
h=accumarray(k,confidence.*excess./max(1,total(i)),[numel(p),1])./(p+35);
end

function [H1,H2,Zc,C1,C2]=lexical_features(a,b)
% 固定的语言模型名称特征，行是语义组，列是词表 ID。没有测试处方或用户编号。
% 两列对应两级主题相关性，未收录的药品保留训练模型打分。编号从 0 起。
groups={
    [67 69 83], [22 54 56 75 76 80 103 119 133 221 227 234];
    [22 54 67 80], [21 45 56 60 69 76 83 97 112 123 133 166];
    [54 61 62 69 73 83], [22 52 67 76 103 133 227 306 372 435];
    [54 60 67 133], [15 22 56 61 62 69 73 76 80 83 97 112 166 216];
    [15 22 54 83], [31 44 56 67 69 71 74 76 97 99 133];
    [54 56 67 69], [15 21 22 31 76 80 83 97 100 133];
    [55 77 97], [22 45 57 80 157 260 404 454];
    [45 56 264 268], [22 43 69 75 76 77 80 86 128 129 271 589];
    [69 81 82 83], [10 22 84 145 212 213 234 267 353 589];
    [10 84 191 212], [22 77 81 83 129 257 297 332 637];
    [66 103 243 382], [9 76 83 107 161 189 210 250 589];
    [48 71 189 589], [4 7 22 41 45 50 59 68 83 118 156 402];
    [41 48 118 402], [1 4 22 45 54 59 60 67 112 146 166 226 493];
    [45 68 83 156 189], [2 22 48 50 69 71 76 107 222 248 296 589];
    [68 71 83 156], [2 9 22 45 48 76 107 189 230 248 296 504];
    [2 27 68 248], [0 4 15 22 29 56 59 77 83 292 338];
    [2 25 29 39 338], [0 3 14 15 22 26 27 71 83 86 248 265];
    [0 2 29 39], [4 22 25 26 27 71 83 86 94 233 265];
    [41 45 118 168 589], [0 1 5 29 39 48 49 76 86 157 226 586];
    [25 29 39 265], [22 41 45 49 80 86 397 434];
    [41 42 86 233], [20 22 29 35 43 45 75 80 182 221 349 387];
    [29 41 69 83 349], [15 22 45 49 54 80 81 86 107 221 265 309];
    [45 83 107 156 189], [29 41 48 68 69 71 76 80 231 296 309 589];
    [22 43 86 197 233], [41 42 75 146 158 182 202 215 221 270 281];
    [42 233 348 481], [20 22 41 43 75 86 197 281 349 589];
    [20 35 42 56], [4 22 43 75 77 86 128 185 233 257 260];
    [4 22 56], [2 7 50 129 149 169 197 257 260 281];
    [22 197 215 233], [4 7 50 75 181 262 276 281 360 588];
    [22 54 197 200], [15 50 83 91 145 158 195 198 202 204 208 233 263 274];
    [15 22 158 200], [35 54 71 83 91 145 189 195 197 202 235 385];
    [22 50 223 260], [7 13 35 76 83 103 105 131 189 221];
    [13 50 107 260], [80 81 83 103 129 185 189 206 228 236 250];
    [22 75 215 281], [7 35 43 86 146 158 197 221 233 257 276];
    [21 40 69 123], [20 22 45 71 76 80 83 164 353 589];
    [9 69 189 589], [22 45 71 76 80 83 86 107 251 453];
    [45 69 76 83 589], [22 50 54 70 71 80 103 107 189 224];
    [49 107 130 295], [45 83 103 123 127 210 229 243 250 309 386 478];
    [41 45 49 86 127], [1 5 20 22 23 80 118 130 182 206 218 353];
    [41 45 49 118 168], [1 5 23 48 86 127 130 157 182 218 353 586 589 651];
    [107 243 309 478], [45 71 83 102 103 130 189 192 210 229 250];
    [41 45 60 80 107], [22 48 69 76 83 85 118 146 157 166 243 295];
    [45 69 80 90 107], [22 41 60 76 83 85 185 260 264 589];
    [45 69 80 83], [22 41 60 76 100 103 107 129 234 284];
    [45 69 80 90], [22 41 75 76 83 107 130 243 295];
    [41 45 85], [0 1 5 22 42 49 71 112 157];
    [41 45 85 157], [22 48 60 76 80 87 107 118 153 407];
    [45 146 388 502], [1 5 41 58 60 196 215 226 281 286];
    [7 274 279 281], [0 1 5 9 22 42 45 77 215 226 280 321];
    [1 5 77 215 281], [0 4 22 42 45 56 129 226 388 390];
    [12 86 129 365], [22 43 45 100 152 234 242 260 264 377];
    [75 215 260 281], [7 22 43 56 77 185 226 233 257 282 381];
    [45 107 231 309], [41 80 243 260 411 438 562 659];
    [107 188 248], [22 45 75 81 83 86 103 146 185 250 381];
    [260 290 332 402], [22 45 75 77 90 185 226 257 264 513];
    [45 107 309 349], [41 80 81 83 86 103 173 185 250 434];
    [4 56 86 349], [22 41 43 45 152 226 233 257 442 469];
    [56 75 257 260], [7 13 22 35 50 77 185];
    [15 54 69 83], [22 31 44 76 97 100 133];
    [4 129 232], [0 2 24 143 230];
};
[H1,H2]=membership(groups,b);
ctx={
    [12 41 100 111 171 194]; % 短气、胸痛、心悸、胸闷、心下悸、憋气
    [14 32 41 111 134 143 160]; % 头痛、头晕、胸痛、胸闷、半身不遂、背痛、四肢麻木
    [22 32 33 35 53 72 82 100 108 131 169 252]; % 食欲不振、头晕、自汗、头昏、盗汗、健忘、少气、心悸、畏寒、多梦、疲乏、面色白
    [9 32 35 72 90 100 131 136 165 342]; % 心烦、头晕、头昏、健忘、烦躁、心悸、多梦、不寐、善惊、痴呆
    [16 46 86 111 153 194 293 346 360]; % 咳嗽、气喘、咳痰、胸闷、声音嘶哑、憋气、喉痒、哮鸣、喉中痰鸣
    [4 14 15 16 23 28 84 105 153 187 288]; % 咽喉痛、头痛、鼻塞、咳嗽、口渴、咽干、咽肿、恶寒发热、声音嘶哑、喷嚏、鼻流涕
    [16 19 28 53 86 120 129 153 293]; % 咳嗽、潮热、咽干、盗汗、咳痰、咳血、消瘦、声音嘶哑、喉痒
    [11 21 22 30 31 96 129 164 175 355]; % 腹满、积滞、食欲不振、疳积、呕吐、腹泻、消瘦、小儿腹痛、小儿腹泻、小儿厌食
    [11 22 24 26 27 31 39 101 121 123 140 145 184]; % 腹满、食欲不振、腹痛、吞酸、胁痛、呕吐、恶心、呃逆、嗳气、嘈杂、反胃、胃痛、心下痞
    [2 22 24 60 82 96 169]; % 大便溏、食欲不振、腹痛、腹冷、少气、腹泻、疲乏
    [70 74 75 89 130 143 157 160 208 230 350 358]; % 骨痛、臂痛、足痛、腰痛、腰膝无力、背痛、四肢疼痛、四肢麻木、关节疼痛、膝肿痛、腿肿痛、肩痛
    [24 37 38 61 62 80 89 224 242 315 366 375 378]; % 腹痛、崩漏、白带、赤白带、不孕、闭经、腰痛、月经过多、经行腹痛、月经过少、经行先后无定期、经期延长、经间期出血
    [32 35 40 44 53 89 108 130 155 156 182 365]; % 头晕、头昏、目昏、耳聋、盗汗、腰痛、畏寒、腰膝无力、须发早白、脱发、血精、不射精
    [23 28 33 65 103 104 129 146 169]; % 口渴、咽干、自汗、五心烦热、口苦、舌干、消瘦、小便频数、疲乏
    [11 34 45 218 240 281]; % 腹满、浮肿、大便秘结、腹中痞块、痰核流注、肥胖
    [4 42 45 84 92 141 214 319]; % 咽喉痛、牙痛、大便秘结、咽肿、牙龈肿痛、口臭、口中生疮、牙龈出血
    [49 88 177 181 202 206 244 306 328 376]; % 湿疮、粉刺、带状疱疹、皮肤瘙痒、阴痒、皮肤结节、红疹、肛门瘙痒、皮肤紫斑、皮肤红斑
    [3 78 89 116 139 146 220 258 334]; % 小便不利、小便不通、腰痛、尿血、小便黄赤、小便频数、小便浑浊、尿痛、尿后余沥
};
Zc=zeros(a,numel(ctx));
for j=1:numel(ctx), Zc(ctx{j}+1,j)=1; end
groups={
    [41 48 118 402], [0 4 50 59 71 189 221 226 493 589];
    [41 48 118 221], [4 29 45 49 71 157 168 226 402 589];
    [45 69 76 83 107 589], [22 41 50 68 70 71 80 103 189 224 309];
    [45 68 83 156 189], [48 50 69 71 76 107 222 231 296 309 504 611];
    [22 54 158 197 200], [15 83 145 195 198 202 204 208 263 274 385 480];
    [22 197 215 233 281], [41 42 43 75 86 146 152 158 221 276 588];
    [22 50 197 208 278], [7 13 145 189 200 204 233 263];
    [54 61 62 69 73 83], [22 52 67 76 103 133 227 306 361 372];
    [54 60 67 69 133], [15 22 56 73 76 80 83 97 112 166 216 476];
    [22 67 69 76 83], [21 54 56 80 100 103 133 227 234 361 589];
    [41 45 49 118 127 218], [1 5 22 23 86 130 168 182 206 295 353 510 586];
    [41 45 60 80 107], [22 48 69 76 83 85 118 146 166 589];
    [83 103 107 250 309], [45 71 81 130 185 189 210 231 243 411 478];
    [50 189 223 260], [7 13 35 71 76 83 103 221 225 589];
    [73 77 81 83 186], [22 48 54 69 231 234 418 589];
    [22 56 75 77 257], [4 7 35 197 215 233 260 281 542];
    [12 86 129 215 260], [22 42 45 75 77 185 226 281 365 377];
    [10 81 83 129], [22 66 82 84 191 212 297 637];
};
[C1,C2]=membership(groups,b);
end

function [A,B]=membership(groups,b)
A=zeros(size(groups,1),b); B=A;
for j=1:size(groups,1)
    A(j,groups{j,1}+1)=1;
    B(j,groups{j,2}+1)=1;
end
end

function ids = select5(score)
assert(all(isfinite(score(:))), '发现非有限分数。');
% 列按药品编号升序排列。稳定排序让同分时较小的编号优先。
[~,order] = sort(score,2,'descend');
ids = order(:,1:5);
end

function [X,Y,tr,te,B] = read_data(root)
d = fullfile(root,'data');
D = vocab_size(fullfile(d,'symptoms.csv'),'symptom_id,symptom_name');
M = vocab_size(fullfile(d,'items.csv'),'item_id,herb_name');
[allIds,X0] = symptoms_file(fullfile(d,'user_features.csv'),D);
N = numel(allIds);
assert(isequal(sort(allIds),(1:N).'), '全体处方编号应从 0 连续排列。');
[~,ord] = sort(allIds);
X = X0(ord,:);
[te,query] = symptoms_file(fullfile(d,'test.csv'),D);
assert(all(te>=1 & te<=N) && numel(unique(te))==numel(te), '测试编号重复或越界。');
assert(isequal(X(te,:),query),'测试症状与完整症状表不一致。');
file = fullfile(d,'train_interactions.csv');
body = csv_body(file,'user_id,item_id');
ij = sscanf(body,'%d,%d',[2,Inf]).'+1;
assert(size(ij,1)==sum(body==char(10)) && all(ij(:,1)>=1 & ij(:,1)<=N) && ...
       all(ij(:,2)>=1 & ij(:,2)<=M), '训练交互的格式或编号有误。');
Y = sparse(ij(:,1),ij(:,2),1,N,M);
assert(nnz(Y)==size(ij,1),'训练交互含重复的处方和药品对。');
tr = find(sum(Y,2)>0);
assert(isequal(sort([tr;te]),(1:N).'),'训练集与测试集有交叠或遗漏。');
assert(isequal([N,numel(tr),numel(te),D,M,nnz(Y)], ...
    [33765,27012,6753,390,805,175943]),'数据规模不符合 2026 竞赛包。');
B = read_vectors(fullfile(root,'features','symptom_bge.npz'),D);
end

function [ids,X] = symptoms_file(file,count)
% 对本题第二列的 JSON 整数数组统一解析，兼容 [7] 和 "[7,12]"。
txt = csv_body(file,'user_id,symptom_ids');
txt = strrep(strrep(strrep(txt,'"',''),'[',''),']','');
% 将换行与逗号分别视为行和列的分隔符，保持每个症状所属的处方。
sep = txt==',' | txt==char(10);
endrow = txt(sep)==char(10);
isID = [true;endrow(1:end-1).'];
txt(sep) = ' ';
nums = sscanf(txt,'%d')+1;
assert(numel(nums)==numel(isID),'症状字段不是合法的整数列表。');
ids = nums(isID);
r = cumsum(isID);
s = nums(~isID);
assert(all(s>=1 & s<=count),'症状编号越界。');
X = sparse(r(~isID),s,1,numel(ids),count);
assert(all(sum(X,2)>0) && nnz(X)==numel(s),'存在空症状或重复症状。');
end

function n = vocab_size(file,header)
txt = csv_body(file,header);
ids = regexp(txt,'(?m)^([0-9]+),','tokens');
n = numel(ids);
v = cellfun(@(c) str2double(c{1}),ids);
assert(n==sum(txt==char(10)) && isequal(v(:),(0:n-1).'), '词表编号或顺序有误。');
end

function txt = csv_body(file,header)
fid = fopen(file,'rb');
if fid<0, error('无法读取 %s',file); end
guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
bytes = fread(fid,Inf,'*uint8').';
if numel(bytes)>=3 && isequal(bytes(1:3),uint8([239 187 191]))
    bytes = bytes(4:end);                 % UTF-8 BOM
end
txt = char(bytes(bytes~=13));
e = find(txt==char(10),1);
assert(~isempty(e) && strcmp(txt(1:e-1),header),'CSV 表头不符，文件为 %s',file);
txt = txt(e+1:end);
if ~isempty(txt) && txt(end)~=char(10), txt(end+1)=char(10); end
end

function B = read_vectors(file,n)
% 原始 NPZ 内含小端 float32、C 顺序的 vectors.npy，使用 MATLAB 直接读取。
tmp = tempname;
mkdir(tmp);
guard = onCleanup(@() rmdir(tmp,'s')); %#ok<NASGU>
archive = fullfile(tmp,'input.zip');
copyfile(file,archive);
unzip(archive,tmp);
fid = fopen(fullfile(tmp,'vectors.npy'),'rb','ieee-le');
if fid<0, error('在 %s 中没有找到 vectors.npy。',file); end
fg = onCleanup(@() fclose(fid));
magic = fread(fid,8,'*uint8').';
assert(isequal(magic,uint8([147 78 85 77 80 89 1 0])), 'BGE 文件的 NPY 版本不匹配。');
hlen = fread(fid,1,'uint16');
head = char(fread(fid,hlen,'*uint8').');
assert(~isempty(strfind(head,'<f4')) && ~isempty(strfind(head,'False')) && ...
    ~isempty(strfind(head,sprintf('(%d, 512)',n))), 'BGE 向量类型或维数不匹配。');
B = fread(fid,[512,n],'single=>double').';
assert(isequal(size(B),[n 512]) && all(isfinite(B(:))) && isempty(fread(fid,1)), ...
    'BGE 数组长度或取值异常。');
clear fg
end

function [root,release] = get_root(src,here)
% 接受完整工程目录、data 子目录或原始 ZIP。完整包优先相对 .m 文件定位。
release = [];
if isempty(src)
    roots = {here,pwd,fullfile(here,'Herb_Recommendation_2026'), ...
             fullfile(pwd,'Herb_Recommendation_2026'),fileparts(here)};
else
    roots = {src,fullfile(src,'Herb_Recommendation_2026')};
    if exist(src,'dir')==7
        [par,child] = fileparts(src);
        if isempty(par), par = pwd; end
        if strcmpi(child,'data'), roots{end+1} = par; end
    end
end
for i=1:numel(roots)
    if has_data(roots{i}), root = roots{i}; return; end
end
if isempty(src)
    dirs = {here,pwd};
    for i=1:2
        a = dir(fullfile(dirs{i},'Herb_Recommendation_2026*.zip'));
        if ~isempty(a), src = fullfile(dirs{i},a(1).name); break; end
    end
end
if ~isempty(src) && exist(src,'file')==2
    tmp = tempname;
    mkdir(tmp);
    release = onCleanup(@() rmdir(tmp,'s'));
    unzip(src,tmp);
    root = fullfile(tmp,'Herb_Recommendation_2026');
    if ~has_data(root), root=tmp; end
    if has_data(root), return; end
end
error('请提供课程原始压缩包或包含 data 和 features 的解压目录。');
end

function ok = has_data(folder)
ok = ~isempty(folder) && exist(fullfile(folder,'data','train_interactions.csv'),'file')==2 ...
    && exist(fullfile(folder,'features','symptom_bge.npz'),'file')==2 ...
    && exist(fullfile(folder,'features','herb_bge.npz'),'file')==2;
end

function write_predictions(path,ids,pred,numItems)
assert(numel(unique(ids))==numel(ids) && isequal(size(pred),[numel(ids),5]), ...
    '提交的记录数量或维数有误。');
assert(all(pred(:)>=0 & pred(:)<numItems & pred(:)==floor(pred(:))) && ...
    all(all(diff(sort(pred,2),1,2)>0)), '每行必须含有 5 个不同的合法药品编号。');
[fid,closer] = create_file(path); %#ok<ASGLU>
fwrite(fid,uint8([239 187 191]),'uint8');
fprintf(fid,'user_id,item_ids\r\n');
fprintf(fid,'%d,"[%d,%d,%d,%d,%d]"\r\n',[ids(:),pred].');
end

function [fid,closer] = create_file(path)
fid = fopen(path,'wb');
if fid<0, error('无法写入 %s，请先关闭占用该文件的程序。',path); end
closer = onCleanup(@() fclose(fid));
end
