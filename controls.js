'use strict';
const $ = id => document.getElementById(id);
const names = Object.keys(catalog.library);
const num = n => n.toLocaleString('en-US');
function group(id,labels,active,callback){
  const parent=$(id);parent.replaceChildren();
  labels.forEach((s,i)=>{
    let b=document.createElement('button');b.type='button';b.textContent=s;
    b.setAttribute('aria-pressed',String(i===active));
    b.onclick=()=>callback(i); parent.appendChild(b);
  });
}
function mark(id,active){Array.from($(id).children).forEach((el,i)=>el.setAttribute('aria-pressed',String(i===active)))}
const cache={};
function load(path){return cache[path]||(cache[path]=new Promise((yes,no)=>{let a=new Image();a.onload=()=>yes(a);a.onerror=no;a.src=path}))}
function base(c,imgs){
  c.fillStyle='#141d21';c.fillRect(0,0,2064,576);
  imgs.forEach((im,i)=>c.drawImage(im,i*1040,0,1024,576));
}
function link(c,x,y,u,v,color,width,alpha){
  c.save();c.globalAlpha=alpha;
  c.beginPath();c.moveTo(x,y);c.lineTo(u+1040,v);
  c.lineWidth=width+2;c.strokeStyle='rgba(5,17,25,.52)';c.stroke();
  c.lineWidth=width;c.strokeStyle=color;c.stroke();
  for(const p of [[x,y],[u+1040,v]]){
    c.beginPath();c.arc(p[0],p[1],width*1.3+2,0,2*Math.PI);
    c.fillStyle=color;c.fill();c.strokeStyle='#19313b';c.lineWidth=2;c.stroke();
  }
  c.restore()
}
let clip=0,sample=0,lines=320,pairVersion=0,seq=null;
function endSequence(){clearInterval(seq);seq=null;$('playRoute').textContent='Play steps'}

const hero=$('heroVideo'),player=$('player');
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;


// One native button per item, with names and keyboard navigation even in the dot-only view.
function pager(id,labels,go){
  const root=$(id);
  group(id,labels,0,go);
  Array.from(root.children).forEach((b,i)=>{
    b.textContent='';b.title=labels[i];
    b.setAttribute('aria-label',labels[i]+', '+(i+1)+' of '+labels.length);
    b.onkeydown=e=>{
      if(e.key!=='ArrowLeft'&&e.key!=='ArrowRight')return;
      e.preventDefault();
      const next=root.children[(i+labels.length+(e.key==='ArrowLeft'?-1:1))%labels.length];
      next.focus({preventScroll:true});next.click();
    };
  });
}

const shots=[0,5,10],shotNames=['Florence Cathedral','Temple courtyard','Coastal lighthouse'];
let videoMode=0,shot=0;
function displayShot(i){
  shot=i;
  mark('chShots',i);
  if(videoMode===0)$('shotTitle').textContent=shotNames[i];
}
// Attach each deferred source once. Scrolling back never resets a loop or a manual pause.
let videoObserver;
function play(el){
  if(el.dataset.src){
    videoObserver?.unobserve(el);
    el.poster=el.dataset.poster;
    el.src=el.dataset.src;
    delete el.dataset.src;
  }
  el.play().catch(()=>{});
}
const speedVideo=$('speedVideo');
play(speedVideo);
function watchVideos(){
  clearTimeout(videoTimer);
  speedVideo.removeEventListener('loadeddata',watchVideos);
  speedVideo.removeEventListener('error',watchVideos);
  const videos=document.querySelectorAll('video[data-src]');
  if(!('IntersectionObserver' in window)){
    videos.forEach(play);
    return;
  }
  videoObserver=new IntersectionObserver(entries=>{
    for(const {target,isIntersecting} of entries){
      if(isIntersecting && target.dataset.src && !(target===hero && videoMode))play(target);
    }
  },{rootMargin:matchMedia('(max-width: 600px)').matches?'80px 0px':'160px 0px'});
  videos.forEach(el=>videoObserver.observe(el));
}
// Prioritize the first frame, with a timeout for data savers and slow connections.
const videoTimer=setTimeout(watchVideos,2000);
if(speedVideo.readyState>=2 || speedVideo.error || location.hash)watchVideos();
else{
  speedVideo.addEventListener('loadeddata',watchVideos);
  speedVideo.addEventListener('error',watchVideos);
}
pager('chShots',shotNames,i=>{
  displayShot(i);play(hero);hero.currentTime=shots[i];
});
hero.addEventListener('timeupdate',()=>{
  if(hero.seeking||videoMode!==0)return;
  const i=hero.currentTime>=10?2:hero.currentTime>=5?1:0;
  if(i===shot)return;
  displayShot(i);
});
displayShot(0);
group('modes',['Video sequences','Image pairs'],0,i=>{
  if(i===videoMode)return;
  videoMode=i;mark('modes',i);$('cuts').hidden=!i;$('sequences').hidden=!!i;
  if(i){hero.pause();choose(clip)}
  else{still();displayShot(shot);play(hero)}
});

const clipNames={
  firenze:'Florence at sunrise',vranov:'Vranov Castle',lighthouse:'Coastal lighthouse',
  duomo:'Florence at dusk',pagoda:'Temple courtyard',heidelberg:'Heidelberg bridge',
  dolomites:'Dolomites at dusk',golden:'Golden pagoda at sunset'
};
pager('roll',names.map(k=>clipNames[k]),choose);
function still(){
  player.pause();player.hidden=true;$('pair').hidden=false;
  $('film').textContent='Play preview';$('toggle').disabled=false;
}
function choose(i){
  clip=i;const d=catalog.library[names[i]];
  sample=d.selected;mark('roll',i);still();
  $('sample').replaceChildren(...d.pairs.map((p,j)=>new Option(p.seconds.map(t=>t.toFixed(1)+' s').join('  ↔  '),String(j))));
  $('sample').value=String(sample);
  drawPair()
}
async function drawPair(){
  let key=++pairVersion,d=catalog.library[names[clip]],p=d.pairs[sample],c=$('pair').getContext('2d');
  let imgs=await Promise.all(p.frames.map(load));if(key!==pairVersion)return;
  base(c,imgs);
  const bytes=atob(inlierPairs[names[clip]][sample]);
  const coord=i=>(bytes.charCodeAt(i)+256*bytes.charCodeAt(i+1))/4;
  const count=bytes.length/8,n=lines===-1?count:Math.min(count,Math.max(0,lines));
  if(lines){
    c.fillStyle='rgba(1,18,24,.16)';c.fillRect(0,0,2064,576);
    c.lineWidth=n>600?1:1.35;
    for(let j=count-1;j>=0;j--){
      const i=j*8,x=coord(i),y=coord(i+2),u=1040+coord(i+4),v=coord(i+6);
      const color='hsl('+Math.round(198-177*y/576)+',98%,67%)';
      const r=j<n&&n<1000?2.6:1.55;
      if(j<n){
        c.strokeStyle=color;c.globalAlpha=n>1000?.15:n>600?.26:.51;
        c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke();
      }
      c.fillStyle=color;c.globalAlpha=j<n?.98:.72;
      c.fillRect(x-r,y-r,2*r,2*r);c.fillRect(u-r,v-r,2*r,2*r)
    }
    c.globalAlpha=1;
  }
  if(videoMode===1)$('shotTitle').textContent=clipNames[names[clip]]+' · '+num(p.total)+' matches';
}
$('toggle').onchange=e=>{lines=Number(e.target.value);drawPair()};
$('sample').onchange=e=>{sample=Number(e.target.value);still();drawPair()};
$('film').onclick=()=>{
  if(!player.hidden){still();return}
  const d=catalog.library[names[clip]];
  player.src=d.file;player.hidden=false;$('pair').hidden=true;
  $('film').textContent='Back to matches';$('toggle').disabled=true;
  play(player);
};

const srcs=['vranov','firenze'],initBlock=[362,399];
let which=0,block=initBlock[0],stage=3,routeVersion=0;
const tags=['Scores','Top 6','Halo','Matches'];
group('which',['Castle window','Cathedral'],0,i=>{endSequence();which=i;block=initBlock[i];stage=3;route()});
group('steps',tags,3,i=>{endSequence();stage=i;route()});
const scores=srcs.map(k=>atob(catalog.routes[k].heat));
function selectBlock(x,y){endSequence();block=32*Math.min(17,Math.max(0,y))+Math.min(31,Math.max(0,x));route()}
$('routes').onclick=e=>{
  let box=e.currentTarget.getBoundingClientRect(),x=(e.clientX-box.left)*2064/box.width;
  if(x<1024)selectBlock(Math.floor(x/32),Math.floor((e.clientY-box.top)*18/box.height));
};
Array.from($('arrow').children).forEach((btn,i)=>btn.onclick=()=>selectBlock(block%32+[-1,0,0,1][i],Math.floor(block/32)+[0,-1,1,0][i]));
$('playRoute').onclick=()=>{
  if(seq){endSequence();return}
  stage=0;route();$('playRoute').textContent='Pause';
  seq=setInterval(()=>{stage++;route();if(stage===3)endSequence()},1750)
};
async function route(){
  let id=++routeVersion,k=srcs[which],lib=catalog.library[k],r=catalog.routes[k],p=lib.pairs[lib.selected];
  let imgs=await Promise.all(p.frames.map(load));if(id!==routeVersion)return;
  const c=$('routes').getContext('2d');base(c,imgs);mark('which',which);mark('steps',stage);
  let x=(block%32)*32,y=Math.floor(block/32)*32,chosen=r.blocks[block],m=r.points[block];
  let core=new Set(),halo=new Set();
  c.fillStyle='rgba(4,18,29,.19)';c.fillRect(0,0,2064,576);
  c.drawImage(imgs[0],x,y,32,32,x,y,32,32);
  c.lineWidth=8;c.strokeStyle='#17222a';c.strokeRect(x,y,32,32);
  c.strokeStyle='#ffe994';c.lineWidth=4;c.strokeRect(x,y,32,32);
  for(let t of chosen){
    let bx=(t%32)*4,by=Math.floor(t/32)*4;
    for(let j=-1;j<=4;j++)for(let i=-1;i<=4;i++){
      if(bx+i<0||bx+i>=128||by+j<0||by+j>=72)continue;
      let n=(by+j)*128+bx+i;halo.add(n);
      if(i>=0&&i<4&&j>=0&&j<4)core.add(n)
    }
  }
  if(!stage){
    c.fillStyle='rgba(5,14,27,.34)';c.fillRect(1040,0,1024,576);
    for(let i=0;i<576;i++){
      let z=scores[which].charCodeAt(block*576+i)/255;
      c.fillStyle='rgba(60,255,222,'+Math.pow(z,3)+')';
      c.fillRect(1040+i%32*32,Math.floor(i/32)*32,31,31)
    }
  }else{
    if(stage>=2)for(let n of halo){
      if(core.has(n))continue;
      c.fillStyle='rgba(255,207,96,.82)';c.fillRect(1040+n%128*8,Math.floor(n/128)*8,7.5,7.5);
    }
    for(let t of chosen){
      let u=1040+t%32*32,v=Math.floor(t/32)*32;
      c.fillStyle='rgba(56,250,216,.36)';c.fillRect(u,v,32,32);
      c.strokeStyle='#072e32';c.lineWidth=5;c.strokeRect(u,v,32,32);
      c.strokeStyle='#72ffea';c.lineWidth=2.8;c.strokeRect(u,v,32,32)
    }
    if(stage===3 && m[0])link(c,m[1],m[2],m[3],m[4],'#fff482',5,1)
  }
  $('routeResult').textContent=[
    'Routing scores for all 576 target blocks',
    'Top 6 blocks · '+core.size+' target tokens',
    'With halo · '+halo.size+' unique target tokens out of 9,216',
    m[0]+(m[0]===1?' match':' matches')+' in this block'+(m[0]?' · 1 highlighted':'')
  ][stage];
}
route();

// Use the same entry as the code repository. Leave the selected text visible
// when the browser disallows clipboard writes, including some offline setups.
{
  const button=$('copyBib'),field=$('bibtex');
  let resetLabel;
  button.onclick=async()=>{
    clearTimeout(resetLabel);
    if(!field.hidden){
      field.hidden=true;
      button.textContent='Copy BibTeX';
      return;
    }
    try{
      await navigator.clipboard.writeText(field.value);
    }catch{
      field.hidden=false;
      field.focus({preventScroll:true});
      field.select();
      let copied=false;
      try{copied=document.execCommand('copy')}catch{}
      if(!copied){
        button.textContent='Hide BibTeX';
        return;
      }
      field.hidden=true;
      button.focus({preventScroll:true});
    }
    button.textContent='Copied!';
    resetLabel=setTimeout(()=>{button.textContent='Copy BibTeX'},1800);
  };
}
