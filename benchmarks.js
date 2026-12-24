'use strict';
(()=>{
  const $=id=>document.getElementById(id);
  const style={
    'UltraMatch':['#2756b7','circle'], 'EDM':['#d46a22','square'],
    'ELoFTR':['#157e95','triangle'], 'SLiM':['#8558a9','diamond'],
    'Exact Top-6':['#157e95','circle'], 'Top-6 + Halo':['#2756b7','square']
  };
  const specs={
    runtime:['Inference time','ms',650,100],
    memory:['Peak inference memory','GiB',25,5],
    training:['Peak training memory','GiB',25,5],
    auc:['Relative pose AUC@5°','%',100,20],
    coverage:['Ground-truth route coverage','%',100,20]
  };
  const iconShapes={triangle:'M0,-5.3 L5,3.9 L-5,3.9Z',diamond:'M0,-5 L5,0 L0,5 L-5,0Z',square:'M-4,-4h8v8h-8Z'};
  const methods=Object.keys(style).slice(0,4);
  const ns='http://www.w3.org/2000/svg';
  const rows=k=>experiments[k];
  const series=k=>k==='coverage'?['Top-6 + Halo','Exact Top-6']:methods;
  const clamp=t=>Math.min(1,Math.max(0,t));
  const ease=t=>clamp(t)**2*(3-2*clamp(t));
  function svg(parent,tag,attrs={},content){
    const node=document.createElementNS(ns,tag);
    for(const k in attrs)node.setAttribute(k,attrs[k]);
    if(content!==undefined)node.textContent=content;
    parent.appendChild(node);return node;
  }
  function marker(parent,name,x,y,scale=1){
    const [color,shape]=style[name],solid=name==='UltraMatch'||name==='Top-6 + Halo';
    const attrs={class:'point',transform:'translate('+x+' '+y+') scale('+scale+')',fill:solid?color:'white',stroke:color};
    return shape==='circle'?svg(parent,'circle',{...attrs,r:4.1}):svg(parent,'path',{...attrs,d:iconShapes[shape]});
  }
  function makeLegend(host,names){
    host.replaceChildren();
    for(const name of names){
      const span=document.createElement('span'),icon=svg(span,'svg',{width:30,height:16,'aria-hidden':'true'});
      svg(icon,'line',{x1:0,y1:8,x2:30,y2:8,stroke:style[name][0],'stroke-width':2.5});
      marker(icon,name,15,8);span.append(name);host.append(span);
    }
  }
  function measurements(k){
    const data=rows(k);
    return [...new Set([...series(k).flatMap(m=>data[m].map(p=>p[0])),...Object.values(data.oom||{})])].sort((a,b)=>a-b);
  }
  function value(k,m,x){
    const d=rows(k),p=d[m].find(point=>point[0]===x);
    return p?p[1].toFixed(2):d.oom?.[m]===x?'OOM':'—';
  }
  function attachTip(p){
    const wrap=p.el.closest('.benchmark'),tip=wrap.querySelector('.readout');
    let idx=0;
    const inspect=position=>{
      idx=Math.max(0,Math.min(p.knots.length-1,position));
      const px=p.knots[idx],left=p.x(px);
      const title=document.createElement('b');title.textContent=px+' px · '+specs[p.k][0];
      tip.replaceChildren(title);
      for(const m of series(p.k)){
        const row=document.createElement('div'),v=document.createElement('span');
        const n=value(p.k,m,px),unit=specs[p.k][1];
        v.textContent=n+(isFinite(parseFloat(n))?(unit==='%'?'%':' '+unit):'');
        row.append(m,v);tip.append(row);
      }
      tip.hidden=false;
      const rect=p.el.getBoundingClientRect(),area=wrap.getBoundingClientRect();
      const pos=rect.left-area.left+left;
      tip.style.left=Math.max(0,Math.min(area.width-tip.offsetWidth,pos+tip.offsetWidth+17>area.width?pos-tip.offsetWidth-12:pos+12))+'px';
      tip.style.top=Math.max(0,rect.top-area.top+42)+'px';
      p.probe.setAttribute('x1',left);p.probe.setAttribute('x2',left);p.probe.style.display='';
    };
    const hide=()=>{tip.hidden=true;p.probe.style.display='none'};
    function pointAt(e){
      const px=e.clientX-p.el.getBoundingClientRect().left;
      const dist=k=>Math.abs(p.x(k)-px);
      inspect(p.knots.reduce((best,k,i)=>dist(k)<dist(p.knots[best])?i:best,0));
    }
    p.el.addEventListener('pointermove',pointAt);
    p.el.addEventListener('click',pointAt);
    p.el.addEventListener('pointerleave',hide);
    p.el.addEventListener('blur',hide);
    p.el.addEventListener('keydown',e=>{
      if(e.key==='Escape')return hide();
      if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
      e.preventDefault();inspect(idx+(e.key==='ArrowLeft'?-1:1));
    });
  }
  function makePlot(key,host){
    const [caption,unit,limit,step]=specs[key];
    const w=host.clientWidth,small=w<390,training=key==='training',coverage=key==='coverage';
    const h=Math.max(243,Math.min(335,w*.68));
    const L=36,T=16,B=T+h,R=w-19;
    const xMax=training?4032:6048;
    const x=n=>L+(R-L)*n/xMax,y=n=>B-h*n/limit;
    const el=svg(host,'svg',{class:'plot',width:w,height:B+103,role:'group',tabindex:0,'aria-label':caption+' by input resolution. Use the left and right arrows to inspect values.'});
    const p={k:key,el,x,y,knots:measurements(key),lines:[],events:[],label:host.querySelector('output')};
    const text=(xx,yy,s,anchor='middle',extra={})=>svg(el,'text',{x:xx,y:yy,'text-anchor':anchor,...extra},s);
    for(let n=0;n<=limit;n+=step){
      svg(el,'line',{x1:L,x2:R,y1:y(n),y2:y(n),class:n?'grid':'axis'});
      text(L-7,y(n)+4,n,'end');
    }
    for(const n of (training?[0,960,2016,3072,4032]:[0,960,2016,3072,4032,5088,6048])){
      svg(el,'line',{x1:x(n),x2:x(n),y1:T,y2:B,class:n?'grid':'axis'});
      text(x(n),B+21,n?Math.round(n/1000)+'K':'0');
    }
    if(unit==='GiB'){
      const level=y(23.57);
      svg(el,'line',{x1:L,x2:R,y1:level,y2:level,class:'capacity'});
      text(training?L+9:R-2,level+16,'23.57 GiB',training?'start':'end',{class:'cap-label'});
    }
    text((L+R)/2,B+46,'Input long edge (px)');
    function curve(g,name,pts,xx,yy,scale=1){
      const path=svg(g,'path',{stroke:style[name][0],fill:'none','stroke-linejoin':'round','stroke-linecap':'round',
        'stroke-width':(name==='UltraMatch'||name==='Top-6 + Halo'?3.1:2.25)*scale});
      const coords=pts.map(([u,v])=>[u,xx(u),yy(v)]);
      p.lines.push({path,coords});
      for(const [u,cx,cy] of coords)p.events.push([u,marker(g,name,cx,cy,scale)]);
    }
    const d=rows(key);
    for(const name of series(key).slice().reverse())curve(el,name,d[name],x,y,small?.84:1);

    // This inset uses the same data and the same reveal position as the main axes.
    if(key==='auc'){
      const l=x(2510),r=R-1,t=y(70),b=y(8),u=l+(small?18:31),v=r-21;
      const xx=n=>u+(n-960)*(v-u)/864,yy=n=>b-25-(n-87)*(b-t-39)/8;
      const g=svg(el,'g');
      svg(g,'rect',{x:l,y:t,width:r-l,height:b-t,fill:'#fff',stroke:'#cfd9d9'});
      svg(g,'rect',{x:x(925),y:y(95.8),width:x(1860)-x(925),height:y(86)-y(95.8),fill:'none',stroke:'#788d9c','stroke-dasharray':'3 3'});
      svg(g,'path',{d:'M'+x(1860)+' '+y(86)+'L'+l+' '+t,stroke:'#94a8b3',fill:'none'});
      for(const n of [87,91,95]){
        svg(g,'line',{x1:u,x2:v,y1:yy(n),y2:yy(n),class:'grid'});
        svg(g,'text',{x:u-4,y:yy(n)+3,'text-anchor':'end','font-size':11},n);
      }
      for(const n of small?[960,1824]:[960,1248,1536,1824])
        svg(g,'text',{x:xx(n),y:b-7,'text-anchor':'middle','font-size':11},n);
      for(const name of ['ELoFTR','EDM','UltraMatch'])
        curve(g,name,d[name].filter(([u])=>u>=960&&u<=1824),xx,yy,.78);
      p.inset=g;
    }
    // The OOM row is outside the y-axis. Crosses encode the failed resolution only.
    if(d.oom){
      const lineY=B+80;
      text(L-5,lineY+4,'OOM','end',{class:'oom'});
      svg(el,'line',{x1:L,x2:R,y1:lineY,y2:lineY,class:'grid'});
      const columns=[...new Set(Object.values(d.oom))];
      for(const u of columns){
        const names=methods.filter(m=>d.oom[m]===u),g=svg(el,'g');
        names.forEach((name,i)=>{
          const cx=x(u),cy=lineY+(i-(names.length-1)/2)*12;
          svg(g,'path',{d:'M-4 -4L4 4M-4 4L4 -4',transform:'translate('+cx+' '+cy+')',stroke:style[name][0],'stroke-width':2.3,fill:'none'});
        });
        if(!training)svg(g,'text',{x:x(u)+13,y:lineY+5},u+' px');
        p.events.push([u,g]);
      }
    }else if(coverage){
      const gain=d['Top-6 + Halo'].at(-1)[1]-d['Exact Top-6'].at(-1)[1];
      const badge=text((L+R)/2,B+84,'Halo at 6K +'+gain.toFixed(2)+(small?' pp':' percentage points'),'middle',{class:'end',style:'fill:#2756b7'});
      p.events.push([6048,badge]);
    }
    p.probe=svg(el,'line',{class:'cursor',y1:T,y2:B,style:'display:none'});
    attachTip(p);
    return p;
  }
  function drawPlot(p,px){
    for(const [u,node] of p.events)node.style.visibility=u<=px?'visible':'hidden';
    for(const {path,coords} of p.lines){
      let d='';
      for(let i=0;i<coords.length;i++){
        const [u,a,b]=coords[i];
        if(u<=px)d+=(i?'L':'M')+a+' '+b;
        else{
          if(i){
            const [last,lx,ly]=coords[i-1],f=(px-last)/(u-last);
            d+='L'+(lx+f*(a-lx))+' '+(ly+f*(b-ly));
          }
          break;
        }
      }
      path.setAttribute('d',d);
    }
    if(p.inset)p.inset.style.opacity=clamp((px-800)/160);
    const main=series(p.k)[0],point=rows(p.k)[main].filter(([v])=>v<=px).at(-1);
    if(!point||p.label.dataset.x===String(point[0]))return;
    const [w,v]=point,unit=specs[p.k][1];
    p.label.dataset.x=w;
    const measured=v.toFixed(2)+(unit==='%'?'':' ')+unit;
    const label=p.k==='coverage'?value(p.k,'Exact Top-6',w)+'% →':'UltraMatch';
    p.label.innerHTML=label+' <b style="color:'+style[main][0]+'">'+measured+'</b> · '+w+' px';
  }

  const speedup=(orig,routed,index)=>(orig[index]/routed[index]).toFixed(2)+'×';
  function renderTransfer(root){
    const labels=['End-to-end (ms)','Coarse (ms)','Memory (GiB)'];
    // Each pair uses one common scale across all four matchers.
    const max=labels.map((_,j)=>Math.max(...experiments.transfer.flatMap(([,a,b])=>[a[j+2],b[j+2]])));
    return experiments.transfer.map(([name,a,b])=>{
      const el=document.createElement('div');
      el.className='transfer-item';
      el.innerHTML='<div class="transfer-head"><h3>'+name+'</h3><div class="gains">'+
        '<span>End-to-end speedup<b>'+speedup(a,b,2)+'</b></span>'+
        '<span>Coarse matching speedup<b>'+speedup(a,b,3)+'</b></span></div></div>';
      labels.forEach((title,j)=>{
        const before=a[j+2],after=b[j+2];
        el.insertAdjacentHTML('beforeend','<div class="measure"><span>'+title+'</span>'+
          '<div class="barset" aria-hidden="true"><i style="width:'+100*before/max[j]+'%"></i><i style="width:'+100*after/max[j]+'%"></i></div>'+
          '<span class="vals">'+before.toFixed(2)+' → <b>'+after.toFixed(2)+'</b></span></div>');
      });
      const auc=[0,1].map(j=>'<span class="vals">AUC@'+(j?10:5)+'° &nbsp;'+a[j].toFixed(1)+' → <b class="'+(b[j]<a[j]?'down':'')+'">'+b[j].toFixed(1)+'</b></span>');
      el.insertAdjacentHTML('beforeend','<div class="measure score">'+auc.join('')+'</div>');
      root.append(el);
      return el.querySelectorAll('.barset i:last-child');
    });
  }
  function table(host,title,headers,values){
    const head=document.createElement('h3');head.textContent=title;host.append(head);
    const scroller=document.createElement('div');scroller.className='scroll';
    const t=document.createElement('table');scroller.append(t);host.append(scroller);
    const tr=t.createTHead().insertRow(),body=t.createTBody();
    const render=rows=>{
      body.replaceChildren();
      for(const row of rows){
        const line=body.insertRow();if(row[0].includes('+ Routing'))line.className='focus';
        row.forEach((s,j)=>{
          const cell=line.insertCell();cell.textContent=s;
          if(headers[j]==='UltraMatch')cell.className='focus';
        });
      }
    };
    headers.forEach((h,i)=>{
      const th=document.createElement('th'),b=document.createElement('button');
      b.textContent=h;b.onclick=()=>{
        const asc=th.getAttribute('aria-sort')!=='ascending';
        Array.from(tr.children).forEach((v,k)=>{v.removeAttribute('aria-sort');v.firstChild.textContent=headers[k]});
        th.setAttribute('aria-sort',asc?'ascending':'descending');b.textContent=h+(asc?' ↑':' ↓');
        const data=values.slice().sort((a,b)=>{
          const v=a[i],w=b[i];
          if(v==='—'||v==='OOM')return w==='—'||w==='OOM'?0:1;
          if(w==='—'||w==='OOM')return -1;
          return (asc?1:-1)*(Number.isFinite(parseFloat(v))?parseFloat(v)-parseFloat(w):v.localeCompare(w));
        });render(data);
      };
      th.append(b);tr.append(th);
    });
    render(values);
  }

  function showTables(wrap,keys){
    if(!keys.length){
      const values=experiments.transfer.flatMap(([name,orig,routed])=>[orig,routed].map((v,i)=>[
        name+(i?' + Routing':''),...v.map((n,j)=>n.toFixed(j<2?1:2)),
        i?speedup(orig,routed,2):'—',i?speedup(orig,routed,3):'—'
      ]));
      table(wrap,'Before and after routing',
        ['Method','AUC@5°','AUC@10°','End-to-end (ms)','Coarse (ms)','Memory (GiB)','End-to-end speedup','Coarse speedup'],values);
    }
    for(const k of keys){
      const names=series(k),data=measurements(k).map(x=>[String(x),...names.map(m=>value(k,m,x))]);
      table(wrap,specs[k].join(' · '),['Long edge (px)',...names],data);
    }
  }

  // Resolution plots loop independently. Transfer bars settle on the final comparison.
  function benchmark(section,keys){
    section.insertAdjacentHTML('beforeend','<div class="chart-tools">'+
      '<button type="button" class="playback">Play</button>'+
      '<button type="button" class="show-data" aria-controls="'+section.id+'-data" aria-expanded="false">View data</button></div>'+
      '<div class="tables" id="'+section.id+'-data" hidden></div>');
    const player=section.querySelector('.playback'),toggle=section.querySelector('.show-data');
    const tables=section.querySelector('.tables'),charts=section.querySelector('.charts');
    const duration=charts?7.1:3.6;
    const cycle=duration+(charts?3:0);
    const knots=[...new Set(keys.flatMap(measurements))].sort((a,b)=>a-b);
    let plots=[],bars=[],width=0,seconds=reduced?cycle:0,anim=null;

    function resize(){
      if(!charts.clientWidth||width===charts.clientWidth)return;
      width=charts.clientWidth;
      section.querySelector('.readout').hidden=true;
      charts.replaceChildren();
      charts.style.setProperty('--n',keys.length);
      const legend=section.querySelector(':scope > .legend');
      if(legend)makeLegend(legend,methods);
      plots=keys.map(k=>{
        const fig=document.createElement('figure');
        fig.innerHTML='<figcaption>'+specs[k][0]+'</figcaption><output aria-live="off"></output>';
        if(!legend){
          const key=document.createElement('div');
          key.className='legend';makeLegend(key,k==='coverage'?series(k).slice().reverse():series(k));
          fig.querySelector('output').before(key);
        }
        charts.append(fig);
        return makePlot(k,fig);
      });
      draw();
    }

    function draw(){
      if(!charts){
        bars.forEach((group,i)=>{
          const progress=ease((seconds-i*.72)/1.25);
          group.forEach(bar=>bar.style.transform='scaleX('+progress+')');
        });
        return;
      }
      // Move along measured resolutions only. Curves end at the last successful measurement.
      const k=Math.min(1,seconds/duration)*(knots.length-1),j=Math.floor(k);
      const px=knots[j]+ease(k-j)*(knots[Math.min(knots.length-1,j+1)]-knots[j]);
      plots.forEach(p=>drawPlot(p,px));
    }
    function stop(){
      if(anim!==null)cancelAnimationFrame(anim);
      anim=null;
      player.textContent=seconds>=cycle?'Replay':seconds===0?'Play':'Resume';
    }
    function start(){
      if(anim!==null)return;
      if(seconds>=cycle)seconds=0;
      const t0=performance.now()-seconds*1000;
      player.textContent='Pause';
      function tick(now){
        const elapsed=Math.max(0,(now-t0)/1000);
        const next=charts?elapsed%cycle:Math.min(elapsed,duration);
        const holding=seconds>=duration&&next>=duration;
        seconds=next;
        if(!holding)draw();
        if(!charts&&seconds>=duration)stop();
        else anim=requestAnimationFrame(tick);
      }
      anim=requestAnimationFrame(tick);
    }
    if(charts){
      resize();
      new ResizeObserver(resize).observe(charts);
    }else{
      bars=renderTransfer(section.querySelector('#transferRows'));
      draw();
    }
    stop();
    toggle.onclick=()=>{
      const open=tables.hidden;
      if(open&&!tables.children.length)showTables(tables,keys);
      tables.hidden=!open;
      toggle.textContent=open?'Hide data':'View data';
      toggle.setAttribute('aria-expanded',String(open));
    };
    const observer=new IntersectionObserver(([entry])=>{
      if(!entry.isIntersecting)return;
      observer.disconnect();
      start();
    },{rootMargin:'0px 0px -16% 0px'});
    if(!reduced)observer.observe(charts||section.querySelector('#transferRows'));
    player.onclick=()=>{
      observer.disconnect();
      if(anim!==null)stop();else start();
    };
  }
  benchmark($('metrics'),['runtime','memory','training']);
  benchmark($('quality'),['auc','coverage']);
  benchmark($('transfer'),[]);
})();
