// Rig in plain JavaScript, number for number the same as scripts/vt/rig.py: rest places + depth, turned in 3D, corrected by keyforms, moved by sway channels and expressions.
// Input: MODEL (json) and named typed arrays. Output per frame: vertex places, layer opacity, draw order, visible triangles.
'use strict';
const RD=Math.PI/180,clamp=(v,a,b)=>v<a?a:v>b?b:v;
class Rig{
  constructor(M,A){
    this.M=M;this.A=A;const n=this.Nv=M.nv;this.P=new Float32Array(n*2);this.px=new Float32Array(n);this.py=new Float32Array(n);this.rx=new Float32Array(n);this.ry=new Float32Array(n);this.x1=new Float32Array(n);this.x2=new Float32Array(n);this.y1=new Float32Array(n);this.z1=new Float32Array(n);
    this.op=new Float32Array(M.parts.length);this.vis=new Uint8Array(M.parts.length).fill(1);this.ix=new Map(M.parts.map((p,i)=>[p.n,i]));
    // rest places with the solved correction, triangle areas at rest
    const {rest,d0,src,sg,tri}=A;this.bx=new Float32Array(n);this.by=new Float32Array(n);
    for(let v=0;v<n;v++){const f=src[v];this.bx[v]=rest[2*v]+d0[2*f]*(sg[v]<0?-1:1);this.by[v]=rest[2*v+1]+d0[2*f+1]}
    const T=tri.length/3;this.ar0=new Float32Array(T);this.sg0=new Float32Array(T);this.my=new Float32Array(T);this.idx=new tri.constructor(tri.length);
    for(let t=0;t<T;t++){const a=tri[3*t],b=tri[3*t+1],c=tri[3*t+2],q=(rest[2*b]-rest[2*a])*(rest[2*c+1]-rest[2*a+1])-(rest[2*b+1]-rest[2*a+1])*(rest[2*c]-rest[2*a]);this.ar0[t]=Math.max(Math.abs(q),1e-3);this.sg0[t]=Math.sign(q);this.my[t]=(rest[2*a+1]+rest[2*b+1]+rest[2*c+1])/3}
    this.exv=[];for(let v=0;v<n;v++)if(A.exix[src[v]]>=0)this.exv.push(v);
    this.jv=[];for(let v=0;v<n;v++)if(A.jix[src[v]]>=0)this.jv.push(v);
    this.nodv=[];for(let v=0;v<n;v++)if(A.head[v]>0)this.nodv.push(v);
  }
  zero(){const e={};for(const c of this.M.sway)e[c.n]=0;return{...e,AngleX:0,AngleY:0,AngleZ:0,BodyX:0,BodyY:0,BodyZ:0,HairFront:0,HairSide:0,Twin:0,Breath:0,Arm:0,ArmL:null,ArmR:null,BallX:0,BallY:0,BrowY:0,EyeL:1,EyeR:1,Smile:0,Wide:0,Form:0,Open:0,A:0,I:0,U:0,E:0,O:0,Pout:0,Secret:0,Puff:0,Skirt:0,Dangle:0,HX:0,HY:0,lat:null,nu:null}}
  // left and right value of a sway channel: 'ArmL' and 'ArmR' replace 'Arm'
  static pair(t,n){const i=n.indexOf('*');if(i>0){const a=Rig.pair(t,n.slice(0,i)),b=Rig.pair(t,n.slice(i+1));return[a[0]*b[0],a[1]*b[1]]}return[t[n+'L']??t[n]??0,t[n+'R']??t[n]??0]}
  yaw(X,k){const a=Math.min(Math.abs(X),29.999),i=Math.floor(a/5),f=a/5-i;let c=0;for(let j=0;j<i;j++)c+=k[j];return Math.sign(X)*(c+k[i]*f)*RD}
  mouth(t){const s=this.M.vow,vs=this.M.vs;let f=t.Form,o=t.Open;for(const k in s){f+=s[k][0]*t[k]/vs;o+=s[k][1]*t[k]/vs}f-=t.Pout+t.Puff/.65;return[clamp(f,-1,1),clamp(o,0,1)]}
  lids(t,e){ // expression weights for one eye
    const K=this.M.ek,w=new Float32Array(this.M.ne),s=t.Smile,vs=this.M.vs;e=clamp(e,0,.9999);let i=0;while(i<K.length-2&&e>=K[i+1])i++;const f=(e-K[i])/(K[i+1]-K[i]);if(i<6)w[i]+=(1-f)*(1-s);if(i+1<6)w[i+1]+=f*(1-s);w[6]=s*(1-e);w[7]=t.Wide;
    const[a,o]=this.mouth(t),b=o*2,hf=[Math.max(-a,0),1-Math.abs(a),Math.max(a,0)],ho=[Math.max(1-b,0),1-Math.abs(b-1),Math.max(b-1,0)];const own=this.M.rounds?clamp(1-t.U/vs-t.O/vs,0,1):1;this.M.grid.forEach(([p,q],j)=>w[8+j]=hf[p+1]*ho[Math.round(q*2)]*own);w[16]=t.U/vs;w[17]=t.O/vs;w[18]=t.Pout;w[19]=t.Secret;w[20]=t.Puff/.65;w[21]=s;w[22]=s*e;return w}
  eval(t0){
    const M=this.M,A=this.A,n=this.Nv,{px,py,rx,ry,x1,x2,y1,z1,P}=this,{src,sg,head,z,Rk,Ry,S,Sk,Ex,exix,w3}=A,CX=M.cx,NY=M.ny,HY=M.hy;let t=t0;const nu=t.nu;if(nu)t={...t,AngleX:t.AngleX+nu[6],AngleY:t.AngleY+nu[7],BodyX:t.BodyX+nu[8]/30};
    const kR=M.scale.Rk,kY=M.scale.Ry,sS=M.scale.S,kK=M.scale.Sk,kE=M.scale.Ex,NS=M.ns;
    // turn knots
    const hat=X=>{const u=(clamp(X,-29.999,29.999)+30)/5,i=Math.floor(u);return[i,u-i]},col=j=>j===6?-1:j<6?j:j-1;const[hi,hf]=hat(t.AngleX),[bi,bf]=hat(t.BodyX*30);
    const HL=[[col(hi),1-hf],[col(hi+1),hf]],HR=[[col(12-hi),1-hf],[col(11-hi),hf]],BL=[[col(bi),1-bf],[col(bi+1),bf]],BR=[[col(12-bi),1-bf],[col(11-bi),bf]];
    // sway channels: left and right half
    const ch=M.sway,wl=new Float32Array(NS),wr=new Float32Array(NS),[aL,aR]=Rig.pair(t,'Arm');for(let k=0;k<ch.length;k++)[wl[k],wr[k]]=Rig.pair(t,ch[k].n);for(let k=ch.length;k<NS;k++){const q=k-ch.length;wl[k]=t.lat?t.lat[q]:0;wr[k]=t.lat?t.lat[q+NS-ch.length]:0}
    const act=[];for(let k=0;k<NS;k++)if(wl[k]!==0||wr[k]!==0)act.push(k);const loc=k=>k<ch.length&&ch[k].loc,ev=k=>k<ch.length&&ch[k].even?1:-1;
    for(let v=0;v<n;v++){
      const f=src[v],g=sg[v],r=g<0,hd=head[v];let X=0,Y=0;const gx=r?-1:1,add=(h,m)=>{for(let q=0;q<2;q++){const c=h[q][0];if(c<0)continue;const i=(f*12+c)*2,w=h[q][1]*m;X+=w*Rk[i];Y+=w*Rk[i+1]}};
      if(M.stiff&&hd>0&&hd<1){add(r?HR:HL,hd);add(r?BR:BL,1-hd)}else add(hd>0?(r?HR:HL):(r?BR:BL),1);
      rx[v]=X*gx*kR;ry[v]=Y*kR;px[v]=this.bx[v];py[v]=this.by[v]}
    for(const k of act){const sc=sS[k],e=ev(k),L=loc(k),a=wl[k]*sc,bx_=wr[k]*sc*-e,by_=wr[k]*sc*e,ox=L?px:rx,oy=L?py:ry;for(let v=0;v<n;v++){const i=(src[v]*NS+k)*2,sx=S[i],sy=S[i+1];if(sx===0&&sy===0)continue;if(sg[v]<0){ox[v]+=bx_*sx;oy[v]+=by_*sy}else{const q=sg[v]===1?a:wr[k]*sc;ox[v]+=q*sx;oy[v]+=q*sy}}}
    if(t.Skirt)for(let v=0;v<n;v++){const f=src[v];rx[v]+=t.Skirt*Sk[2*f]*kK;ry[v]+=t.Skirt*Sk[2*f+1]*kK*(sg[v]<0?-1:1)}
    if(t.Dangle)for(const[a,b,cx,cy,g]of M.hang){const q=t.Dangle*g,c=Math.cos(q),s=Math.sin(q),R=A.rest;for(let v=a;v<b;v++){const ux=R[2*v]-cx,uy=R[2*v+1]-cy;px[v]+=ux*(c-1)+uy*s;py[v]+=-ux*s+uy*(c-1)}}
    // expressions
    const el=this.lids(t,t.EyeL),er=this.lids(t,t.EyeR),NE=M.ne,ke=[];for(let k=0;k<NE;k++)if(el[k]||er[k])ke.push(k);
    for(const v of this.exv){const b=exix[src[v]]*NE,r=sg[v]<0,w=sg[v]===1?el:er;let X=0,Y=0;for(const k of ke){const i=(b+k)*2;X+=w[k]*Ex[i];Y+=w[k]*Ex[i+1]}px[v]+=(r?-X:X)*kE;py[v]+=Y*kE}
    // lids, gaze and mouth move in the measure of the turned face
    if(t.AngleX!==0&&this.jv.length){const k=M.scale.J,J=A.J;for(const v of this.jv){const ex=px[v]-this.bx[v],ey=py[v]-this.by[v];if(ex===0&&ey===0)continue;const r=sg[v]<0,b=A.jix[src[v]]*12,g=r?-1:1;let p=0,q=0,s=0,u=0;for(const[c,w]of r?HR:HL){if(c<0||w===0)continue;const i=(b+c)*4;p+=w*J[i];q+=w*J[i+1];s+=w*J[i+2];u+=w*J[i+3]}px[v]+=k*(p*ex+g*q*ey);py[v]+=k*(g*s*ex+u*ey)}}
    // nod keyforms
    if(t.AngleY!==0&&!M.stiff){const u=(clamp(t.AngleX,-29.999,29.999)+30)/15,i=Math.floor(u),f=u-i,y=t.AngleY/10,b=y<0?0:5,wa=(1-f)*y*kY,wb=f*y*kY;for(const v of this.nodv){const q=src[v]*10,r=sg[v]<0,a1=(q+b+(r?4-i:i))*2,b1=(q+b+(r?3-i:i+1))*2,g=head[v];rx[v]+=(r?-1:1)*g*(wa*Ry[a1]+wb*Ry[b1]);ry[v]+=g*(wa*Ry[a1+1]+wb*Ry[b1+1])}}
    // pose
    const Xn=t.AngleX/30,B=t.BodyX,Yn=t.AngleY/10,Zn=t.AngleZ/10,Bz=t.BodyZ/.3,F=[Xn,B,Xn*Xn,Xn**3,B*B,Yn,Yn*Yn,Zn,Bz,Zn*Zn,Xn*Yn,Xn*Zn,Yn*Zn,B*Bz,t.Breath,t.Arm,1],dot=k=>{let s=0;for(let i=0;i<17;i++)s+=F[i]*k[i];return s};
    const a=this.yaw(t.AngleX,M.yk),b=this.yaw(t.BodyX*30,M.bk),ph=((t.AngleY<0?M.pit[0]:M.pit[1])*t.AngleY+M.pit[2])*RD,ro=(dot(M.rh)+(nu?nu[0]:0))*RD,rb=(dot(M.rb)+(nu?nu[3]:0))*RD,up=-(M.by||0)*(t.BodyY||0),Tx=dot(M.THx)+(nu?nu[1]:0),Ty=dot(M.THy)+(nu?nu[2]:0)+up,Ux=dot(M.TBx)+(nu?nu[4]:0),Uy=dot(M.TBy)+(nu?nu[5]:0)+up;
    const ca=Math.cos(a),sa=Math.sin(a),cp=Math.cos(ph),sp=Math.sin(ph),cr=Math.cos(ro),sr=Math.sin(ro);
    for(let v=0;v<n;v++){const u=px[v]-CX,zz=z[src[v]],h=head[v];if(h>0){x1[v]=u*ca+zz*sa;z1[v]=-u*sa+zz*ca;if(M.stiff)x1[v]+=(zz*(cp-1)+(py[v]-HY)*sp)*sa}if(h<1){const q=b*w3[4*v];x2[v]=u*Math.cos(q)+zz*Math.sin(q)}else x2[v]=0;if(h===0)x1[v]=0}
    // outline rule: surface that turns away stays on the outline
    const eps=.03,R=A.rest;for(const[s,w]of M.rows){const h=head[s];let m;const val=v=>x1[v]*head[v]+x2[v]*(1-head[v]);if(a>0){m=-1e9;for(let v=s;v<s+w;v++){const l=eps*(R[2*v]-R[2*s]),c=val(v)-l;m=Math.max(m,c);const d=m+l-val(v);if(d){x1[v]+=d;x2[v]+=d}}}else{m=1e9;for(let v=s+w-1;v>=s;v--){const l=eps*(R[2*v]-R[2*s]),c=val(v)-l;m=Math.min(m,c);const d=m+l-val(v);if(d){x1[v]+=d;x2[v]+=d}}}}
    for(let v=0;v<n;v++){x1[v]+=rx[v];x2[v]+=rx[v];y1[v]=(M.stiff?(py[v]-HY)*(1-(1-cp)*sa*sa)-z[src[v]]*sp:(py[v]-HY)*cp-z1[v]*sp)+(HY-NY)+ry[v]}
    if(M.line)this.contour(a);
    for(let v=0;v<n;v++){const h=head[v];let X=0,Y=0;if(h>0){X=(x1[v]*cr-y1[v]*sr+CX+Tx+t.HX)*h;Y=(x1[v]*sr+y1[v]*cr+NY+Ty+t.HY)*h}if(h<1){const q=rb*w3[4*v+1],w=w3[4*v+2],y=py[v]-NY+ry[v],c=Math.cos(q),s=Math.sin(q);X+=(x2[v]*c-y*s+CX+Ux*w)*(1-h);Y+=(x2[v]*s+y*c+NY+Uy*w3[4*v+3])*(1-h)}P[2*v]=X;P[2*v+1]=Y}
    this.t=t;this.opacity(t);this.order(t0.AngleX);return P}
  contour(a){const q=this.M.line,{x1,y1}=this,h=q.h,w=q.w,sg=a===0?1:Math.sign(a),ex=new Float32Array(h),ey=new Float32Array(h),nx=new Float32Array(h).fill(1),ny=new Float32Array(h),[q0,q1]=q.q||[-1.1,.9],R=[];
    const fold=(s,w)=>{let m=-1e9,my=0;for(let k=0;k<w;k++){const i=s+(sg>0?k:w-1-k),l=.012*k,v=x1[i]*sg-l;if(k===0){m=v;my=y1[i]}else if(v>m){my+=(y1[i]-my)*Math.min((v-m)/.5,1);m=v}const u=clamp((m-v)/4,0,1),c=u*u*(3-2*u);x1[i]=(m+l)*sg;y1[i]=y1[i]*(1-c)+my*c}};
    if(q.fe)for(let r=0;r<h;r++)fold(q.face+r*w,w);
    for(let r=0;r<h;r++){const p=[];for(let c=0;c<w;c++)if(q.fp[r*w+c])p.push([x1[q.face+r*w+c],y1[q.face+r*w+c]]);
      if(q.fe)for(let e=0;e<2;e++){const u=q.fe[2*r+e],c=Math.floor(u),f=u-c,i=q.face+r*w+c;p.push([x1[i]*(1-f)+x1[i+1]*f,y1[i]*(1-f)+y1[i+1]*f])}R.push(p)}
    for(let g=0;g<(q.fe?2:1);g++){
      for(let r=0;r<h;r++){const p=R[r],d=v=>(v[0]*nx[r]+v[1]*ny[r])*sg;let m=-1e9,s=0,X=0,Y=0;for(const v of p)m=Math.max(m,d(v));for(const v of p){const k=Math.exp((d(v)-m)/q.tie);s+=k;X+=k*v[0];Y+=k*v[1]}ex[r]=X/s;ey[r]=Y/s}
      for(let r=0;r<h;r++){const u=clamp(r,1,h-2),tx=ex[u+1]-ex[u-1],ty=Math.max(ey[u+1]-ey[u-1],.3*Math.abs(tx)),l=Math.max(Math.hypot(tx,ty),1e-3);nx[r]=ty/l;ny[r]=-tx/l}}
    for(let r=0;r<h;r++)for(let c=0;c<q.c;c++){const k=(q0+(q1-q0)*c/(q.c-1))*sg,v=q.line+r*q.c+c;x1[v]=ex[r]+nx[r]*k;y1[v]=ey[r]+ny[r]*k}
    if(q.within?.length){const g=[],[e0,e1]=q.edge;let m=-1e9;for(let r=0;r<h;r++)g.push(m=Math.max(m,ey[r]+1e-3*r));
      for(const[a,b,w]of q.within)for(let r=a;r<b;r+=w)fold(r,w);
      for(const[a,b]of q.within)for(let v=a;v<b;v++){let i=1;while(i<h-1&&g[i]<y1[v])i++;const f=clamp((y1[v]-g[i-1])/Math.max(g[i]-g[i-1],1e-3),0,1),e=(ex[i-1]*(1-f)+ex[i]*f)*sg-e0,k=x1[v]*sg;if(e-k<e1)x1[v]=(e-e1*Math.exp(Math.max((e-k)/e1-1,-40)))*sg}}}
  opacity(t){const X=t.AngleX,[f,o]=this.mouth(t),vs=this.M.vs,uo=Math.max(t.U,t.O)/vs,op=Math.max((Math.max(o,uo)-.02)/.07,0),pw=clamp((-f-.5)/.35,0,1)*clamp(1-op,0,1)*clamp(1-uo,0,1),s=t.Smile,cre=e=>clamp((e-.08)/.45,0,1)*(1-s)+s*(.3+.7*e);
    const C={X,x:-X,ax:Math.abs(X),bx:30*t.BodyX,open:op,pout:pw,el:t.EyeL,er:t.EyeR,cl:cre(t.EyeL),cr:cre(t.EyeR),sm:s,wd:t.Wide,Y:t.AngleY},S_=this.M.shows||{},pl=(p,v)=>{if(v<=p[0][0])return p[0][1];for(let i=1;i<p.length;i++)if(v<p[i][0]){const a=p[i-1],b=p[i];return a[1]+(b[1]-a[1])*(v-a[0])/(b[0]-a[0])}return p[p.length-1][1]};
    for(const k in S_)C[k]=t[k]??S_[k];this.M.parts.forEach((p,i)=>{let a=1;if(p.op)for(const[c,q]of p.op)a*=pl(q,C[c]);this.op[i]=a})}
  order(X){const O=this.M.order;let k=0;const a=Math.abs(X);for(const v of O.th)if(a>v)k++;this.list=O.lists[k===0?0:k+(X>0?O.th.length:0)]}
  // index buffer of the visible triangles in drawing order; returns the count
  triangles(only){
    const{P,sg0,ar0,my,idx,op,vis}=this,tri=this.A.tri,M=this.M,X=this.t.AngleX;let k=0;const area=t=>{const a=2*tri[3*t],b=2*tri[3*t+1],c=2*tri[3*t+2];return(P[b]-P[a])*(P[c+1]-P[a+1])-(P[b+1]-P[a+1])*(P[c]-P[a])};
    for(const i of only||this.list){if(op[i]<=.004||!vis[i])continue;const p=M.parts[i],th=p.cull,rev=p.over&&(p.side==='l'?X<-p.over[0]:X>p.over[0]);
      for(let t=p.t0;t<p.t1;t++){const q=area(t),s=q*sg0[t];if(Math.abs(q)<1e-4||(p.flip?s:Math.abs(q))/ar0[t]<th)continue;if(rev&&(s>0||my[t]>p.over[1]))continue;idx[k++]=tri[3*t];idx[k++]=tri[3*t+1];idx[k++]=tri[3*t+2]}}
    return k}
}
