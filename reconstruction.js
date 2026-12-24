'use strict';
(() => {
  const host = document.getElementById('viewer3d');
  if (!host) return;
  const css = document.createElement('style');
  css.textContent = `
    #viewer3d{max-width:1040px;margin:auto}
    #viewer3d .r3-stage{position:relative;isolation:isolate;background:#0a101b;aspect-ratio:5/3}
    #viewer3d .r3-stage canvas{position:absolute;inset:0;width:100%;height:100%;max-width:none;background:transparent}
    #viewer3d #recon{cursor:grab;touch-action:none;outline-offset:3px}
    #viewer3d #recon:active{cursor:grabbing}
    #viewer3d .r3-tools{position:absolute;top:12px;right:12px;display:flex;gap:3px;padding:4px;background:rgba(7,14,27,.84);border:1px solid #ffffff24;border-radius:10px}
    #viewer3d .r3-tools button{height:35px;width:36px;min-height:0;padding:0;display:grid;place-items:center;background:none;border:0;color:#e2eafc;border-radius:6px}
    #viewer3d .r3-tools button:hover{background:#ffffff25}
    #viewer3d .r3-tools button[aria-pressed=true]{background:#315cc3;color:#fff}
    #viewer3d .r3-steps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;padding-top:12px}
    #viewer3d .r3-steps button{background:none;border:none;border-radius:0;border-top:3px solid #dce1eb;color:#526077;font-size:15px;padding:8px 0 3px;line-height:1.25}
    #viewer3d .r3-steps button[aria-current=step],#viewer3d .r3-steps button:hover{border-color:#2854ba;color:#162238;font-weight:650}
    #viewer3d .r3-status{position:absolute;inset:0;display:grid;align-content:center;color:white;background:#0a101b}
    #viewer3d .r3-status img{width:100%}
    @media(max-width:680px){
      #viewer3d .r3-stage{margin-bottom:53px}
      #viewer3d .r3-tools{top:calc(100% + 8px);right:50%;transform:translateX(50%);gap:3px;padding:3px;background:#f1f4fb;border:0}
      #viewer3d .r3-tools button{height:36px;width:37px;color:#162238}
      #viewer3d .r3-tools button:hover{background:#dee5f6}
      #viewer3d .r3-tools button[aria-pressed=true]{background:#2854ba;color:#fff}
      #viewer3d .r3-tools svg{width:18px;height:18px}
      #viewer3d .r3-steps{gap:4px;padding-top:8px}
      #viewer3d .r3-steps button{font-size:12px;overflow-wrap:anywhere}
    }`;
  document.head.append(css);
  host.innerHTML = `
    <div class="r3-stage">
      <canvas aria-hidden="true" class="r3-geometry"></canvas>
      <canvas id="recon" tabindex="0" aria-label="Drag to orbit, scroll or pinch to zoom. Use arrow keys to rotate, plus and minus to zoom, and Home to reset."></canvas>
      <div class="r3-tools" role="group" aria-label="Point cloud controls"></div>
      <div class="r3-status" role="status">Loading reconstruction…</div>
    </div>
    <div class="r3-steps" role="group" aria-label="Reconstruction stages"></div>`;
  const el = s => host.querySelector(s);
  const overlay = el('#recon'), ctx = overlay.getContext('2d');
  let layer = el('.r3-geometry');
  const message = el('.r3-status');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const names = ['Facade','Courtyard','Terrace'];
  const chapters = ['Input images','Matches','Camera poses','Point cloud'];
  const times = [0,1.3,3.75,6.2], end = 8.1;
  const aspect = 0.6, clamp = (x,a=0,b=1) => Math.min(b,Math.max(a,x));
  const ease = x => (x=clamp(x),x*x*(3-2*x));
  const blend = (a,b,f) => a+(b-a)*f;
  const palette = ['#ffe289','#9ce7ff','#ffb78a','#c5c5ff','#9dffee'];
  let width=0,height=0,scene=null,revision=0,current=-1;
  let t=0,yaw=0,tilt=0,zoom=1,orbit=0,auto=!reduced,showCams=false,step=-1;
  let frame=0,last=0,dirty=true,visible=false;
  function addTool(key,label,path,fn) {
    const b=document.createElement('button');
    b.type='button'; b.className='r3-'+key; b.title=label; b.setAttribute('aria-label',label);
    b.innerHTML='<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+path+'"/></svg>';
    b.onclick=fn; el('.r3-tools').append(b);
    return b;
  }
  addTool('replay','Replay reconstruction','M4 10a8 8 0 1 1 1 7 M4 4v6h6 M10 9l5 3-5 3Z',()=>seek(0));
  const orbitBtn=addTool('orbit','Automatic orbit','M12 4a8 8 0 1 0 0 16a8 8 0 1 0 0-16 M12 9c14 0 15 6 0 6S-2 9 4 9 M9 7l3 2-3 2',()=>{
    explore(); auto=!auto; invalidate();
  });
  const camBtn=addTool('cameras','Show camera poses','M3 6h12v12H3z M15 10l6-3v10l-6-3 M7 10h4',()=>{
    explore(); showCams=!showCams; invalidate();
  });
  addTool('out','Zoom out','M5 12h14',()=>scale(.82));
  addTool('in','Zoom in','M5 12h14 M12 5v14',()=>scale(1.22));
  addTool('reset','Reset view','M3 9V4h5 M16 4h5v5 M3 15v5h5 M16 20h5v-5 M12 9a3 3 0 1 0 0 6a3 3 0 1 0 0-6',()=>{
    explore();resetPose();invalidate();
  });
  const buttons=chapters.map((label,i)=>{
    const b=document.createElement('button');
    b.type='button'; b.textContent=label;
    b.onclick=()=>seek(i);el('.r3-steps').append(b);
    return b;
  });
  function resetPose() { yaw=tilt=orbit=0;zoom=1;auto=!reduced;showCams=false }
  function seek(i) {
    t=i===3?end:times[i];last=0;resetPose();invalidate();
  }
  function explore() { t=end }
  function scale(ratio) {
    explore(); zoom=clamp(zoom*ratio,.5,6); invalidate();
  }
  function rotate(dx,dy) {
    explore();auto=false;
    yaw+=dx;tilt=clamp(tilt+dy,-83,58);invalidate();
  }
  const fingers=new Map();
  const distance=()=>{const [a,b]=[...fingers.values()];return Math.hypot(a[0]-b[0],a[1]-b[1])};
  overlay.onpointerdown=e=>{
    if(e.button!==0)return;
    if(e.isTrusted&&overlay.setPointerCapture)overlay.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId,[e.clientX,e.clientY]);
  };
  overlay.onpointermove=e=>{
    const prev=fingers.get(e.pointerId);
    if(!prev)return;
    const before=fingers.size===2?distance():0;
    fingers.set(e.pointerId,[e.clientX,e.clientY]);
    if(before>1)scale(distance()/before);
    else if(fingers.size===1){
      const ratio=132/overlay.clientWidth;
      rotate((e.clientX-prev[0])*ratio,(e.clientY-prev[1])*ratio);
    }
  };
  overlay.onlostpointercapture=overlay.onpointerup=overlay.onpointercancel=e=>fingers.delete(e.pointerId);
  overlay.addEventListener('wheel',e=>{
    e.preventDefault();
    scale(Math.exp(-clamp(e.deltaY*(e.deltaMode?17:1),-200,200)*.0017));
  },{passive:false});
  overlay.onkeydown=e=>{
    const keys={ArrowUp:()=>rotate(0,4),ArrowDown:()=>rotate(0,-4),ArrowLeft:()=>rotate(-5,0),ArrowRight:()=>rotate(5,0),
      '+':()=>scale(1.2),'=':()=>scale(1.2),'-':()=>scale(1/1.2),Home:()=>seek(3)};
    if(keys[e.key]){e.preventDefault();keys[e.key]()}
  };

  // A script-local callback supports file:// without fetch, cross-origin images, or a global registry.
  function bytes(str) {
    const raw=atob(str),arr=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++)arr[i]=raw.charCodeAt(i);
    return arr;
  }
  function unpack(data) {
    for(const key of ['xyz','sparse']){
      const q=new DataView(bytes(data[key]).buffer);
      const pts=new Float32Array(q.byteLength/2);
      for(let i=0;i<pts.length;i++)pts[i]=data.origin[i%3]+q.getUint16(2*i,true)*data.extent[i%3]/65535;
      data[key]=pts;
    }
    data.rgb=bytes(data.rgb);
    return data;
  }
  function getCloud(key) {
    return new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src='reconstruction-data/'+key+'.js';
      script.loadCloud=resolve;
      script.onload=script.onerror=()=>{script.remove();reject(new Error('Point cloud unavailable'))};
      document.head.append(script);
    });
  }
  function photo(key,i){
    return new Promise((ok,no)=>{
      const im=new Image();
      im.onload=()=>ok(im);im.onerror=no;
      im.src='reconstruction-data/'+key+'-'+i+'.jpg';
    });
  }
  async function select(i) {
    if(i===current&&scene){seek(3);return}
    const first=current===-1;
    current=i;
    const id=++revision,key=names[i].toLowerCase();
    mark('cloudScene',i);
    scene=null;
    const title=document.getElementById('state3d');
    title.textContent=names[i]+' · UltraMatch R6 + COLMAP';
    message.hidden=false;message.textContent='Loading reconstruction…';
    try{
      const [data,a,b]=await Promise.all([getCloud(key),photo(key,0),photo(key,1)]);
      if(id!==revision)return;
      const model=unpack(data);model.images=[a,b];
      backend.upload(model);
      title.textContent+=' · '+model.total.toLocaleString('en-US')+' points';
      title.title=model.cameras.length+' registered cameras · '+(model.xyz.length/3).toLocaleString('en-US')+' sampled points in viewer';
      scene=model;message.hidden=true;
      seek(first&&!reduced?0:3);
    }catch(err){
      if(id!==revision)return;
      message.innerHTML='<img src="clouds/'+key+'.jpg" alt="'+names[i]+' point cloud">';
      console.warn('Showing static reconstruction preview.',err);
    }
  }

  // Project in the same world coordinate frame as the registered COLMAP cameras.
  function projection(model,phase) {
    const [target,heading,elevation,distance,span]=model.view;
    const a=(heading+yaw+10*Math.sin(orbit))*Math.PI/180;
    const e=(elevation+tilt+3*(1-phase))*Math.PI/180;
    const ca=Math.cos(a),sa=Math.sin(a),ce=Math.cos(e),se=Math.sin(e);
    const rows=[[sa,-ca,0],[-ca*se,-sa*se,-ce],[ca*ce,sa*ce,-se]];
    rows.forEach((r,j)=>r.push((j===2?distance:0)-r[0]*target[0]-r[1]*target[1]-r[2]*target[2]));
    // Leave room for camera frusta near the ground when the overlay is enabled.
    const focal=distance/span*zoom*blend(.76,showCams?.84:1,phase);
    const project=([x,y,z])=>{
      const [u,v,d]=rows.map(r=>r[0]*x+r[1]*y+r[2]*z+r[3]);
      return [width*(.5+focal*u/d),height*.5+width*focal*v/d,d];
    };
    return {rows,project,focal,diameter:3.5*clamp(Math.sqrt(zoom),.7,2.5)*width/1150};
  }

  // Use hardware depth testing where available. All vertices are actual sampled fused points.
  function gpu(canvas) {
    const gl=canvas.getContext('webgl',{alpha:false,antialias:true,preserveDrawingBuffer:true});
    if(!gl)return null;
    const program=gl.createProgram();
    function shader(type,source){
      const sh=gl.createShader(type);gl.shaderSource(sh,source);gl.compileShader(sh);
      if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(program,sh);
    }
    shader(gl.VERTEX_SHADER,`
      attribute vec3 xyz, rgb;
      uniform vec4 right, down, front;
      uniform float focal, diameter;
      varying lowp vec3 color;
      void main(){
        vec4 p=vec4(xyz,1.);
        float z=dot(front,p);
        gl_Position=vec4(2.*focal*dot(right,p),-3.3333333*focal*dot(down,p),z-.2,z);
        gl_PointSize=diameter;
        color=rgb;
      }`);
    shader(gl.FRAGMENT_SHADER,`
      precision mediump float;
      varying lowp vec3 color;
      void main(){
        if(distance(gl_PointCoord,vec2(.5))>.50) discard;
        gl_FragColor=vec4(color,1.);
      }`);
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.clearColor(10/255,16/255,27/255,1);
    const props=['xyz','rgb'].map((name,i)=>{
      const attr=gl.getAttribLocation(program,name);
      const buffer=gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.enableVertexAttribArray(attr);
      gl.vertexAttribPointer(attr,3,i?gl.UNSIGNED_BYTE:gl.FLOAT,!!i,0,0);
      return {name,buffer};
    });
    const u=['right','down','front','focal','diameter'].map(k=>gl.getUniformLocation(program,k));
    return {
      upload(s) {
        for(const {name,buffer} of props) {
          gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,s[name],gl.STATIC_DRAW);
        }
      },
      draw(p,count) {
        gl.viewport(0,0,width,height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
        p.rows.forEach((r,j)=>gl.uniform4fv(u[j],r));
        gl.uniform1f(u[3],p.focal);gl.uniform1f(u[4],Math.max(1.8,p.diameter));
        gl.drawArrays(gl.POINTS,0,count);
      },
      limit:1500
    };
  }

  // A software z-buffer preserves orbit, touch and camera overlays in browsers without WebGL.
  function cpu(canvas) {
    const ctx=canvas.getContext('2d',{alpha:false});
    let colors,depth,bitmap,pixels;
    return {
      limit:920,
      upload(s){
        colors=new Uint32Array(s.rgb.length/3);
        const channel=new Uint8Array(colors.buffer);
        for(let i=0,j=0;i<s.rgb.length;i+=3,j+=4){
          channel[j]=s.rgb[i];channel[j+1]=s.rgb[i+1];channel[j+2]=s.rgb[i+2];channel[j+3]=255;
        }
      },
      draw(p,count){
        if(!bitmap||bitmap.width!==width){
          bitmap=ctx.createImageData(width,height);
          pixels=new Uint32Array(bitmap.data.buffer);
          depth=new Float32Array(pixels.length);
        }
        depth.fill(Infinity);pixels.fill(0xff1b100a);
        const [r,d,f]=p.rows, xyz=scene.xyz, w=width,h=height,F=w*p.focal;
        const radius=clamp(Math.floor(p.diameter*.51),1,3);
        for(let k=0,i=0;k<count;k++,i+=3) {
          const x=xyz[i],y=xyz[i+1],z=xyz[i+2];
          const v=x*f[0]+y*f[1]+z*f[2]+f[3];if(v<.1)continue;
          const m=F/v;
          const u=((x*r[0]+y*r[1]+z*r[2]+r[3])*m+w*.5)|0;
          const b=((x*d[0]+y*d[1]+z*d[2]+d[3])*m+h*.5)|0;
          if(u<radius||u>=w-radius||b<radius||b>=h-radius)continue;
          const index=u+b*w,c=colors[k];
          for(let j=index-w*radius;j<=index+w*radius;j+=w){
            for(let at=j-radius;at<=j+radius;at++)if(depth[at]>v){pixels[at]=c;depth[at]=v}
          }
        }
        ctx.putImageData(bitmap,0,0);
      }
    };
  }
  let backend;
  function useSoftware() {
    const replacement=layer.cloneNode(false);
    layer.replaceWith(replacement);layer=replacement;
    backend=cpu(layer);
    if(scene)backend.upload(scene);
    resize();
  }
  try{backend=gpu(layer)||cpu(layer)}catch(err){useSoftware()}
  layer.addEventListener('webglcontextlost',event=>{event.preventDefault();useSoftware()});

  function line(a,b,color,weight,opacity) {
    ctx.globalAlpha=opacity;ctx.strokeStyle=color;ctx.lineWidth=weight;
    ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
  }
  function dot(x,y,r,color,opacity) {
    ctx.globalAlpha=opacity;ctx.fillStyle=color;
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
  }
  function cameraLayer(p,alpha) {
    const unit=Math.max(.65,width/1150);
    scene.cameras.forEach((corners,i)=>{
      const selected=scene.pair.includes(i);
      const path=corners.map(p.project);
      if(path.some(v=>v[2]<.1))return;
      ctx.beginPath();
      for(let n=1;n<5;n++){
        ctx.moveTo(...path[0].slice(0,2));ctx.lineTo(...path[n].slice(0,2));ctx.lineTo(...path[1+n%4].slice(0,2));
      }
      ctx.lineWidth=(selected?2:1)*unit;
      ctx.strokeStyle=selected?'#ffda85':'#9adaff';
      ctx.globalAlpha=alpha*(selected?1:.74);ctx.stroke();
      if(selected)dot(path[0][0],path[0][1],3*unit,'#ffe6a9',alpha);
    });
  }
  function sparseLayer(p,opacity) {
    const xyz=scene.sparse, radius=Math.max(1.45,width/590);
    ctx.globalAlpha=opacity*.72;ctx.fillStyle='#a6bddc';
    for(let i=0;i<xyz.length;i+=3){
      const [x,y,z]=p.project([xyz[i],xyz[i+1],xyz[i+2]]);
      if(z>0)ctx.fillRect(x,y,radius,radius);
    }
  }
  // Matched observations are direct UltraMatch pairs associated with one COLMAP track.
  // As the two photos recede, each pair of screen points meets at its own triangulated location.
  function transition(p) {
    const morph=ease((t-3.7)/1.45),exit=ease((t-5.95)/1.25);
    const sprite=width/1000;
    const centers=scene.pair.map(i=>p.project(scene.cameras[i][0]));
    const imageRects=scene.images.map((img,i)=>{
      const w=width*.471,h=w*img.height/img.width;
      const x=width*(i?.507:.022),y=(height-h)/2;
      const r=[x,y,w,h];
      if(morph<1) {
        const dw=w*(1-.92*morph),dh=h*(1-.92*morph);
        const cx=blend(x+w*.5,centers[i][0],morph),cy=blend(y+h*.5,centers[i][1],morph);
        ctx.globalAlpha=(1-.27*ease((t-1.1)/.95))*(1-morph*morph);
        ctx.drawImage(img,cx-dw*.5,cy-dh*.5,dw,dh);
      }
      return r;
    });
    if(t<1.2)return;
    scene.tracks.forEach((track,i)=>{
      const appear=ease((t-1.2-i*.022)/.62);
      if(!appear)return;
      const color=palette[i%palette.length],world=p.project(track.slice(4));
      const pixels=imageRects.map(([x,y,w,h],j)=>[
        blend(x+track[2*j]*w,world[0],morph),blend(y+track[2*j+1]*h,world[1],morph)
      ]);
      const a=pixels[0],b=pixels[1];
      const opacity=appear*(1-exit);
      if(morph<1)line(a,[blend(a[0],b[0],appear),blend(a[1],b[1],appear)],color,1.15*sprite,opacity*(1-morph)*.65);
      for(const [x,y] of pixels){
        dot(x,y,3.5*sprite,'#0a101b',opacity);
        dot(x,y,2.5*sprite,color,opacity);
      }
      if(morph>.55&&i<6)for(const center of centers)line(center,world,color,1.5*sprite,ease((morph-.55)/.45)*opacity*.8);
    });
  }

  function render() {
    const newStep=t<times[1]?0:t<times[2]?1:t<times[3]?2:3;
    if(newStep!==step) {
      buttons.forEach((b,i)=>{if(i===newStep)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')});
      step=newStep;
    }
    const dense=ease((t-6)/2.1);
    const p=projection(scene,dense);
    const count=Math.round(dense*scene.xyz.length/3);
    backend.draw(p,count);
    ctx.clearRect(0,0,width,height);
    const cameras=showCams?1:ease((t-4)/1.1)*(1-ease((t-6.9)/1.2));
    if(cameras>0){
      if(t<end)sparseLayer(p,cameras*(1-dense));
      cameraLayer(p,cameras);
    }
    if(t<7.2)transition(p);
    ctx.globalAlpha=1;
  }
  function schedule() {
    if(!frame&&scene&&visible&&!document.hidden)frame=requestAnimationFrame(tick);
  }
  function invalidate() {
    camBtn.setAttribute('aria-pressed',String(showCams));
    orbitBtn.setAttribute('aria-pressed',String(auto));
    dirty=true;schedule();
  }
  function tick(now) {
    frame=0;
    if(!visible||!scene||document.hidden)return;
    if(!dirty&&last&&now-last<(backend.limit===920?48:31)){schedule();return}
    const delta=last?Math.min(.1,(now-last)/1000):0;
    last=now;
    if(t<end)t=Math.min(t+delta,end);
    else if(auto)orbit+=delta*.32;
    render();
    dirty=false;
    if(t<end||auto)schedule();
  }
  function resize(){
    const target=5*Math.round(Math.min(backend.limit,Math.max(360,host.clientWidth*Math.min(2,window.devicePixelRatio||1)))/5);
    if(width!==target||layer.width!==target){
      width=target;height=Math.round(width*aspect);
      overlay.width=layer.width=width;overlay.height=layer.height=height;
    }
    invalidate();
  }
  new ResizeObserver(resize).observe(host);
  pager('cloudScene',names,select);
  resize();
  new IntersectionObserver(([entry],obs)=>{
    if(!entry.isIntersecting)return;
    obs.disconnect();
    if(current===-1)select(0);
  },{rootMargin:'800px 0px'}).observe(host);
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    last=0;
    if(visible){if(current===-1)select(0);schedule()}
  },{rootMargin:'0px 0px -10% 0px'}).observe(host);
  document.addEventListener('visibilitychange',()=>{last=0;schedule()});
})();
