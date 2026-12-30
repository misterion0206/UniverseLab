import {useEffect, useRef, useState} from "react"

export type World = {
  rule:string, seed:number, kind:string, shape:number[], size:number, edges:number[][],
  stats:{period:number|null, start:number|null, activity:number, compressed:number},
  card:string, frames:Uint8Array[]
}

export function unpack(world: Omit<World,"frames"> & {frames:string}): World {
  const raw=atob(world.frames), length=world.shape.reduce((x,y)=>x*y,1)
  const frames=Array.from({length:world.size},(_,t)=>{
    const frame=new Uint8Array(length)
    for(let j=0;j<length;j++){
      const k=t*length+j
      frame[j]=world.kind==="field"?raw.charCodeAt(k):(raw.charCodeAt(k>>3)>>(7-(k&7)))&1
    }
    return frame
  })
  return {...world,frames}
}

export function View({world,tick,diff}:{world:World,tick:number,diff:boolean}){
  const ref=useRef<HTMLCanvasElement>(null)
  const [zoom,Z]=useState(1),[angle,A]=useState(.55),[slice,S]=useState(-1)
  const [offset,O]=useState([0,0])
  const drag=useRef<number[]|null>(null)
  const volume=world.kind==="volume", field=world.kind==="field"
  useEffect(()=>{
    const canvas=ref.current!, c=canvas.getContext("2d")!
    const a=world.frames[tick], base=world.frames[16]
    const color=(i:number)=>diff&&a[i]!==base[i]?"#ffac62":a[i]?"#68e4ce":"#152839"
    c.setTransform(1,0,0,1,0,0)
    c.clearRect(0,0,1280,720)
    c.translate(640+offset[0],360+offset[1]);c.scale(zoom,zoom)
    if(volume && slice===-1){
      const co=Math.cos(angle),si=Math.sin(angle)
      const dots:number[][]=[]
      a.forEach((n,i)=>{
        if(!n&&!(diff&&base[i]))return
        const x=i%20-9.5,y=Math.floor(i/20)%20-9.5,z=Math.floor(i/400)-9.5
        const u=x*co+z*si,v=z*co-x*si
        dots.push([u*22,y*20+v*10,v-y*.5,i])
      })
      dots.sort((a,b)=>a[2]-b[2])
      for(const [x,y,d,i] of dots){
        c.globalAlpha=.64+d*.018
        c.fillStyle=color(i);c.fillRect(x-7,y-7,14,14)
        c.fillStyle="#edfff9";c.fillRect(x-7,y-7,14,2)
      }
      c.globalAlpha=1
    }else if(world.kind==="graph"){
      const points=Array.from(a,(_,i)=>{
        const phi=2.399963*i,r=Math.sqrt((i+1)/96)
        return [Math.cos(phi)*r*570,Math.sin(phi)*r*317]
      })
      c.lineWidth=1.5
      for(const [x,y] of world.edges){
        c.strokeStyle=a[x]&&a[y]?"#448884":"#243e4e"
        c.beginPath();c.moveTo(points[x][0],points[x][1])
        c.lineTo(points[y][0],points[y][1]);c.stroke()
      }
      points.forEach(([x,y],i)=>{
        c.fillStyle=color(i);c.beginPath();c.arc(x,y,11,0,2*Math.PI);c.fill()
        c.strokeStyle="#6193a5";c.stroke()
      })
    }else{
      const w=volume?20:128,h=volume?20:72,s=volume?34:10
      for(let k=0;k<w*h;k++){
        const i=volume?slice*400+k:k, u=a[i]/255
        c.fillStyle=field&&(!diff||a[i]===base[i])?
          `rgb(${14+85*u},${34+196*u},${49+155*u})`:color(i)
        c.fillRect((k%w-w/2)*s,(Math.floor(k/w)-h/2)*s,s-1,s-1)
      }
    }
  },[world,tick,diff,zoom,offset,angle,slice,volume,field])
  return <>
    <div className="lens">
      <canvas width="1280" height="720" ref={ref} aria-label="唯讀宇宙，可拖曳移動或旋轉"
        onPointerDown={e=>{drag.current=[e.clientX,e.clientY];e.currentTarget.setPointerCapture(e.pointerId)}}
        onPointerMove={e=>{
          if(!drag.current)return
          const [x,y]=drag.current,dx=e.clientX-x,dy=e.clientY-y
          drag.current=[e.clientX,e.clientY]
          if(volume&&slice===-1)A(a=>a+dx*.012)
          else {const ratio=1280/e.currentTarget.clientWidth;O(([x,y])=>[x+dx*ratio,y+dy*ratio])}
        }}
        onLostPointerCapture={()=>{drag.current=null}}/>
    </div>
    <div className="row viewbar">
      <span className="legend">{field?"場強度":"開啟"}</span>
      {diff&&<span className="legend hot">與第 16 步不同</span>}
      {volume&&<select aria-label="切片" value={slice} onChange={e=>S(+e.target.value)}>
        <option value={-1}>3D 旋轉</option>
        {Array.from({length:20},(_,i)=><option key={i} value={i}>Z = {i}</option>)}
      </select>}
      <div className="row tools">
        <button aria-label="縮小" onClick={()=>Z(z=>Math.max(1,z/2))}>−</button>
        <button title="視角重設" onClick={()=>{Z(1);O([0,0]);A(.55)}}>{zoom}×</button>
        <button aria-label="放大" onClick={()=>Z(z=>Math.min(8,z*2))}>＋</button>
      </div>
    </div>
  </>
}
