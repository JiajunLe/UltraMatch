'use strict';
// Linked ETH3D views. Matching runs independently at each input resolution.
// The full-resolution photos provide a fixed reference when changing passes.
(()=>{
  const root=document.getElementById('explorer');
  if(!root)return;
  const css=document.createElement('style');
  css.textContent=`
    #explorer{--gap:8px}
    #explorer .toolrow,#explorer .zoomtools,#explorer #spot,#explorer #resolution{
      display:flex;align-items:center;justify-content:center;gap:6px;flex-wrap:wrap;margin:0}
    #explorer .toolrow{justify-content:space-between;gap:10px;margin-bottom:15px}
    #explorer button{font-size:14px;padding:6px 12px;min-height:38px}
    #explorer .zoomtools button[data-step]{font-size:20px;line-height:1;min-width:38px;padding:5px}
    #explorer .zoomtools output{font-size:15px;min-width:48px;font-weight:600}
    #explorer #spot button{border:0;background:none;color:var(--muted);font-weight:500;border-radius:24px}
    #explorer #spot button:hover,#explorer #spot button[aria-pressed=true]{background:var(--faint);color:var(--ink)}
    #explorer .photos,#explorer .lenses{position:relative;display:grid;grid-template-columns:1fr 1fr;gap:var(--gap)}
    #explorer .photos canvas,#explorer .lenses canvas{display:block;width:100%;min-width:0;background:var(--faint)}
    #explorer .photos canvas{aspect-ratio:3/2;cursor:crosshair;touch-action:pan-y;user-select:none}
    #explorer .photos canvas.zoomed{touch-action:none;cursor:grab}
    #explorer .photos canvas.dragging{cursor:grabbing}
    #explorer .photos canvas:focus-visible{outline:3px solid #7296df;outline-offset:2px}
    #explorer .photos .overlay{position:absolute;inset:0;pointer-events:none;width:100%;height:100%;background:transparent}
    #explorer .lenses{margin-top:var(--gap)}
    #explorer .lenses canvas{aspect-ratio:4/1}
    @media(max-width:1080px){
      #explorer #spot{order:3;flex-basis:100%}
      #explorer .toolrow{gap:6px}
    }
    @media(max-width:650px){
      #explorer{--gap:5px}
      #explorer .photos{grid-template-columns:1fr}
      #explorer .lenses canvas{aspect-ratio:1.65/1}
      #explorer button{font-size:13px;min-height:34px;padding:6px 9px}
      #explorer .zoomtools button[data-step]{min-width:34px}
      #explorer #spot,#explorer #resolution,#explorer .zoomtools{gap:4px}
      #explorer .toolrow{justify-content:center;gap:7px 14px}
      #explorer #spot button{padding:5px 8px}
    }
  `;
  document.head.append(css);
  root.innerHTML=`
    <div class="toolrow">
      <div id="resolution" role="group" aria-label="Matching resolution"></div>
      <div id="spot" role="group" aria-label="Inspect a detail"></div>
      <div class="zoomtools">
        <button type="button" id="dots" aria-pressed="true" title="Show or hide sampled match points">Points</button>
        <button type="button" data-step="-1" aria-label="Zoom out">−</button>
        <output aria-label="Zoom" aria-live="off">1×</output>
        <button type="button" data-step="1" aria-label="Zoom in">+</button>
        <button type="button" id="fitPair" title="Fit both photographs">Reset</button>
      </div>
    </div>
    <div class="photos">
      <canvas tabindex="0" aria-label="Source image. Move to inspect, click or scroll to zoom, drag to pan. Use arrows to pan, plus or minus to zoom and Escape to reset."></canvas>
      <canvas tabindex="0" aria-label="Target image. Both views are linked. Use arrows to pan, plus or minus to zoom and Escape to reset."></canvas>
      <canvas class="overlay" aria-hidden="true"></canvas>
    </div>
    <div class="lenses">
      <canvas aria-label="Magnified source point"></canvas>
      <canvas aria-label="Magnified target point"></canvas>
    </div>`;
  const find=s=>root.querySelector(s);
  const panes=Array.from(root.querySelectorAll('.photos canvas:not(.overlay)'));
  const lenses=Array.from(root.querySelectorAll('.lenses canvas'));
  const overlay=find('.overlay'),subtitle=document.getElementById('point');
  const names=catalog.scenes.map(s=>s.key[0].toUpperCase()+s.key.slice(1));
  const levels=['2K','4K','6K'];
  const labels={
    facade:['Stone crest','Paneled door','Arch bricks'],
    courtyard:['Arched window','Windowsill','Crate by the wall'],
    terrace:['Window frame','Distant window','Lawn edge']
  };
  const W=6048,H=4032,T=1008,MAX=32;
  const clamp=(n,lo,hi)=>Math.max(lo,Math.min(hi,n));
  const rect=(x,y,w,h)=>({x:clamp(x-w/2,0,W-w),y:clamp(y-h/2,0,H-h),w,h});
  const blank=()=>[rect(W/2,H/2,W,H),rect(W/2,H/2,W,H)];
  const files=new Map(),images=new Map();
  let scene=0,level=2,chosen=0,zoom=1,views=blank(),dots=true,points=null,active=0,version=0;
  let frame=0,dirty=false,hover=null;
  const palette=['#86dbff','#7deaff','#5cf9f7','#80ffd3','#bbff93','#e4ff7e','#ffed76','#ffd47e','#ffae89','#ff928c'];

  // Script payloads also load under file://. Each item stores the four native
  // coordinates in tenths of a pixel. No network requests to third parties.
  function predictions(file){
    if(files.has(file))return files.get(file);
    const job=new Promise((resolve,reject)=>{
      const tag=document.createElement('script');
      tag.src='explore-data/'+file+'.js';
      tag.onload=()=>{
        try{
          const bytes=atob(tag.pairs);
          if(!bytes.length||bytes.length%8)throw new Error('Invalid points');
          const xy=new Float32Array(bytes.length/2);
          for(let i=0;i<xy.length;i++)xy[i]=(bytes.charCodeAt(2*i)+bytes.charCodeAt(2*i+1)*256)/10;
          resolve(xy);
        }catch(e){reject(e)}
        finally{tag.remove()}
      };
      tag.onerror=()=>{tag.remove();reject(new Error('Cannot load '+file))};
      document.head.append(tag);
    });
    files.set(file,job);
    return job;
  }
  function image(path){
    if(!images.has(path)){
      const img=new Image();
      img.decoding='async';
      img.onload=()=>redraw(true);
      img.src=path;
      images.set(path,img);
    }
    const img=images.get(path);
    images.delete(path);images.set(path,img);
    if(images.size>42)images.delete(images.keys().next().value);
    return img.complete&&img.naturalWidth?img:null;
  }
  const value=(side,axis)=>points[active+2*side+axis];
  const center=side=>[value(side,0),value(side,1)];
  function nearest(side,x,y){
    let id=0,best=Infinity;
    for(let i=2*side;i<points.length;i+=4){
      const dx=points[i]-x,dy=points[i+1]-y,d=dx*dx+dy*dy;
      if(d<best){best=d;id=i-2*side}
    }
    return id;
  }
  function position(view,x,y){
    return [(x-view.x)/view.w,(y-view.y)/view.h];
  }
  function select(side,u,v){
    const view=views[side],other=1-side;
    active=nearest(side,view.x+u*view.w,view.y+v*view.h);
    // Keep the actual corresponding point in the opposite view, including
    // when the selected surfaces have different depth and parallax.
    const [x,y]=center(other),[a,b]=position(views[other],x,y);
    if(a<0||a>1||b<0||b>1){
      views[other]=rect(x,y,view.w,view.h);
      dirty=true;
    }
  }

  function surface(canvas){
    const dpr=Math.min(window.devicePixelRatio||1,2);
    const w=Math.round(canvas.clientWidth*dpr),h=Math.round(canvas.clientHeight*dpr);
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    const ctx=canvas.getContext('2d');
    ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);
    return ctx;
  }
  function paintPhoto(ctx,side,view){
    const key=catalog.scenes[scene].key;
    const w=ctx.canvas.width,h=ctx.canvas.height;
    const overview=image('details/'+key+'-'+side+'-0.jpg');
    if(overview)ctx.drawImage(overview,view.x/5.6,view.y/5.6,view.w/5.6,view.h/5.6,0,0,w,h);
    if(view.w>W/2)return;
    // Only decode the tiles visible in either viewport or the two detail strips.
    const px=x=>Math.round((x*T-view.x)*w/view.w),py=y=>Math.round((y*T-view.y)*h/view.h);
    for(let r=Math.floor(view.y/T);r<4&&r*T<view.y+view.h;r++){
      for(let c=Math.floor(view.x/T);c<6&&c*T<view.x+view.w;c++){
        const tile=image('explore-data/'+key+'-'+side+'-'+r+'-'+c+'.jpg');
        if(tile)ctx.drawImage(tile,px(c),py(r),px(c+1)-px(c),py(r+1)-py(r));
      }
    }
  }
  function paintPoints(ctx,side,view){
    const w=ctx.canvas.width,h=ctx.canvas.height,ratio=w/ctx.canvas.clientWidth;
    const extent=Math.min(1,Math.pow(ctx.canvas.clientWidth*zoom/2150,2));
    const count=Math.floor(points.length/4*extent);
    const size=ratio*(zoom<4?1.65:2.3);
    ctx.save();
    ctx.fillStyle='rgba(8,18,40,.14)';ctx.fillRect(0,0,w,h);
    ctx.globalAlpha=.82;
    for(let i=0;i<count*4;i+=4){
      const u=(points[i+2*side]-view.x)/view.w,v=(points[i+2*side+1]-view.y)/view.h;
      if(u<0||v<0||u>1||v>1)continue;
      ctx.fillStyle=palette[Math.min(9,Math.floor(points[i+1]*10/H))];
      ctx.fillRect(u*w-size/2,v*h-size/2,size,size);
    }
    ctx.restore();
  }
  function ring(ctx,x,y,r){
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
    ctx.lineWidth=4;ctx.strokeStyle='#101829';ctx.stroke();
    ctx.lineWidth=2;ctx.strokeStyle='#ffe978';ctx.stroke();
    ctx.beginPath();ctx.arc(x,y,1.65,0,Math.PI*2);ctx.fillStyle='#ffeb72';ctx.fill();
  }
  function paint(){
    frame=0;
    if(!overlay.clientWidth)return;
    if(points&&hover){
      select(...hover);hover=null;
    }
    const ctx=surface(overlay),box=overlay.getBoundingClientRect();
    ctx.scale(overlay.width/box.width,overlay.height/box.height);
    const selected=[];
    for(const side of [0,1]){
      const pane=panes[side],lens=lenses[side],view=views[side];
      if(dirty){
        const photo=surface(pane);
        paintPhoto(photo,side,view);
        if(points&&dots)paintPoints(photo,side,view);
      }
      const detail=surface(lens);
      if(!points)continue;
      const [x,y]=center(side),[u,v]=position(view,x,y);
      const paneRect=pane.getBoundingClientRect();
      selected.push([paneRect.left-box.left+u*paneRect.width,paneRect.top-box.top+v*paneRect.height]);
      const lw=Math.min(430,view.w*.38,lens.clientWidth*.94);
      const crop=rect(x,y,lw,lw*lens.height/lens.width);
      paintPhoto(detail,side,crop);
      const [a,b]=position(crop,x,y);
      detail.scale(lens.width/lens.clientWidth,lens.height/lens.clientHeight);
      ring(detail,a*lens.clientWidth,b*lens.clientHeight,9);
    }
    if(selected.length){
      ctx.beginPath();ctx.moveTo(...selected[0]);ctx.lineTo(...selected[1]);
      ctx.strokeStyle='#111d35cc';ctx.lineWidth=3.5;ctx.stroke();
      ctx.strokeStyle='#ffe978';ctx.lineWidth=1.7;ctx.stroke();
      for(const [x,y] of selected)ring(ctx,x,y,9);
    }
    dirty=false;
  }
  function redraw(all=false){
    dirty=dirty||all;
    if(!frame)frame=requestAnimationFrame(paint);
  }

  function clearPreset(){
    if(chosen<0)return;
    chosen=-1;mark('spot',-1);
  }
  function setZoom(next,centered=false){
    if(!points)return;
    zoom=clamp(next,1,MAX);
    views=views.map((view,side)=>{
      const [x,y]=center(side),[a,b]=centered?[.5,.5]:position(view,x,y);
      return rect(x+(.5-a)*W/zoom,y+(.5-b)*H/zoom,W/zoom,H/zoom);
    });
    panes.forEach(p=>p.classList.toggle('zoomed',zoom>1));
    find('output').textContent=(Math.round(zoom*10)/10)+'×';
    hover=null;redraw(true);
  }
  function focusDetail(i,amount=8){
    if(!points)return;
    const [x,y]=catalog.scenes[scene].points[i].xy0;
    active=nearest(0,x,y);
    chosen=i;mark('spot',i);setZoom(amount,true);
  }
  function reset(){focusDetail(0,1)}
  function pan(side,dx,dy){
    if(!points||zoom<=1)return;
    clearPreset();
    views=views.map(r=>rect(r.x+(.5+dx)*r.w,r.y+(.5+dy)*r.h,r.w,r.h));
    hover=null;select(side,.5,.5);
    redraw(true);
  }
  async function show(i,n){
    const token=++version;
    const update=i===scene&&points;
    const previous=update?center(0):null;
    const key=catalog.scenes[i].key;
    if(scene!==i){chosen=0;views=blank();images.clear()}
    scene=i;level=n;points=null;hover=null;redraw(true);
    mark('scene',i);mark('resolution',n);
    group('spot',labels[key],chosen,j=>focusDetail(j));
    const heading=names[i]+' · '+2016*(n+1)+' × '+1344*(n+1);
    subtitle.textContent=heading+' · Loading matches…';
    try{
      const xy=await predictions(key+'-'+levels[n]);
      if(token!==version)return;
      points=xy;
      subtitle.textContent=heading+' · '+(points.length/4).toLocaleString('en-US')+' matches';
      if(previous){
        active=nearest(0,...previous);
        setZoom(zoom);
      }else reset();
    }catch(error){
      if(token===version)subtitle.textContent=heading+' · Could not load matches';
      console.error(error);
    }
  }
  for(const side of [0,1]){
    const pane=panes[side];
    const cursor=e=>{
      const r=pane.getBoundingClientRect();
      return [clamp((e.clientX-r.left)/r.width,0,1),clamp((e.clientY-r.top)/r.height,0,1)];
    };
    pane.addEventListener('wheel',e=>{
      if(!points||(zoom<=1&&e.deltaY>0))return;
      e.preventDefault();
      const dy=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?400:1);
      clearPreset();select(side,...cursor(e));
      setZoom(zoom*Math.exp(clamp(-dy*.0035,-.65,.65)));
    },{passive:false});
    const contacts=new Map();
    let moved=false,startX=0,startY=0;
    const distance=()=>{
      const [a,b]=Array.from(contacts.values());
      return Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY));
    };
    pane.addEventListener('pointerdown',e=>{
      if(!points||e.button!==0)return;
      if(e.isTrusted&&pane.setPointerCapture)pane.setPointerCapture(e.pointerId);
      contacts.set(e.pointerId,e);
      if(contacts.size===1){
        startX=e.clientX;startY=e.clientY;moved=false;
      }else{
        moved=true;
        const [a,b]=Array.from(contacts.values()).map(cursor);
        clearPreset();select(side,(a[0]+b[0])/2,(a[1]+b[1])/2);
      }
    });
    pane.addEventListener('pointermove',e=>{
      if(!points)return;
      if(!contacts.has(e.pointerId)){
        if(e.pointerType==='mouse'&&contacts.size===0){
          clearPreset();hover=[side,...cursor(e)];redraw();
        }
        return;
      }
      if(contacts.size>1){
        const before=distance();contacts.set(e.pointerId,e);
        setZoom(zoom*distance()/before);return;
      }
      const previous=contacts.get(e.pointerId);
      contacts.set(e.pointerId,e);
      if(!moved&&Math.hypot(startX-e.clientX,startY-e.clientY)<4)return;
      moved=true;pane.classList.add('dragging');
      pan(side,(previous.clientX-e.clientX)/pane.clientWidth,(previous.clientY-e.clientY)/pane.clientHeight);
    });
    function release(e){
      if(!contacts.delete(e.pointerId))return;
      if(contacts.size===0)pane.classList.remove('dragging');
      if(e.type==='pointerup'&&!moved&&points){
        clearPreset();select(side,...cursor(e));
        setZoom(zoom*2.5,true);
      }
    }
    for(const event of ['pointerup','pointercancel','lostpointercapture'])pane.addEventListener(event,release);
    pane.addEventListener('keydown',e=>{
      const steps={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]};
      if(Object.hasOwn(steps,e.key))pan(side,...steps[e.key]);
      else if(e.key==='='||e.key==='+')setZoom(zoom*2,true);
      else if(e.key==='-')setZoom(zoom/2,true);
      else if(e.key==='Escape'||e.key==='0')reset();
      else return;
      e.preventDefault();
    });
  }
  root.querySelectorAll('[data-step]').forEach(b=>b.onclick=()=>setZoom(zoom*2**Number(b.dataset.step),true));
  find('#dots').onclick=()=>{
    dots=!dots;find('#dots').setAttribute('aria-pressed',String(dots));redraw(true);
  };
  find('#fitPair').onclick=reset;
  pager('scene',names,i=>show(i,level));
  group('resolution',levels,level,i=>show(scene,i));
  new ResizeObserver(()=>redraw(true)).observe(find('.photos'));
  show(scene,level);
})();
