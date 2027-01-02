import {useEffect, useRef, useState} from "react"

export type Shape = {kind:string, shape:number[], edges:number[][]}

/** Turn a run of stored frames into one byte per cell. Field bytes are display levels only. */
export function unpack(text:string, shape:number[], count:number, field:boolean):Uint8Array[]{
  const raw=atob(text), length=shape.reduce((x,y)=>x*y,1)
  return Array.from({length:count},(_,t)=>{
    const frame=new Uint8Array(length)
    for(let j=0;j<length;j++){
      const k=t*length+j
      frame[j]=field?raw.charCodeAt(k):(raw.charCodeAt(k>>3)>>(7-(k&7)))&1
    }
    return frame
  })
}

const checksum=(a:Uint8Array)=>a.reduce((h,v)=>Math.imul(h^v,16777619)>>>0,2166136261)
const VIEWS:Record<string,[number,number]>={"斜視":[.55,.47],"正面":[0,0],"俯視":[0,1.5708],"側面":[1.5708,0]}
const HOME={zoom:1,offset:[0,0],yaw:.55,pitch:.47}

/** Drawing only. Rotation, slicing and zoom change the picture, never the frame. */
export function View({world,frame,base,label}:{world:Shape,frame?:Uint8Array,base?:Uint8Array,label:string}){
  const ref=useRef<HTMLCanvasElement>(null)
  const [cam,C]=useState(HOME)
  const [axis,X]=useState(""),[layer,L]=useState(0)
  const drag=useRef<number[]|null>(null)
  const volume=world.kind==="volume", field=world.kind==="field", graph=world.kind==="graph"
  const dims=volume?world.shape:[] // z, y, x
  const depth=axis?dims["zyx".indexOf(axis)]:0
  const turning=volume&&!axis
  const move=(dx:number,dy:number)=>C(c=>turning
    ?{...c,yaw:c.yaw+dx*.012,pitch:Math.max(-1.5708,Math.min(1.5708,c.pitch+dy*.012))}
    :{...c,offset:[c.offset[0]+dx,c.offset[1]+dy]})
  const scale=(by:number)=>C(c=>({...c,zoom:Math.max(1,Math.min(8,c.zoom*by))}))

  useEffect(()=>{
    const canvas=ref.current!, c=canvas.getContext("2d")!
    c.setTransform(1,0,0,1,0,0)
    c.clearRect(0,0,1280,720)
    if(!frame)return
    const a=frame
    const differs=(i:number)=>!!base&&a[i]!==base[i]
    const color=(i:number)=>differs(i)?"#ffac62":a[i]?"#68e4ce":"#152839"
    const shade=(i:number)=>{const u=a[i]/255;return `rgb(${14+85*u},${34+196*u},${49+155*u})`}
    c.translate(640+cam.offset[0],360+cam.offset[1]);c.scale(cam.zoom,cam.zoom)
    if(turning){
      const [Z,Y,W]=dims, s=440/Math.max(Z,Y,W)
      const cy=Math.cos(cam.yaw),sy=Math.sin(cam.yaw),cp=Math.cos(cam.pitch),sp=Math.sin(cam.pitch)
      const dots:number[][]=[]
      a.forEach((n,i)=>{
        if(!n&&!(base&&base[i]))return
        const x=i%W-(W-1)/2,y=Math.floor(i/W)%Y-(Y-1)/2,z=Math.floor(i/(W*Y))-(Z-1)/2
        const u=x*cy+z*sy,v=z*cy-x*sy
        dots.push([u*s,(y*cp+v*sp)*s,v*cp-y*sp,i])
      })
      dots.sort((p,q)=>p[2]-q[2])
      const half=s*.33, reach=Math.max(Z,Y,W)
      for(const [x,y,d,i] of dots){
        c.globalAlpha=Math.max(.3,Math.min(1,.65+d/reach*.6))
        c.fillStyle=color(i);c.fillRect(x-half,y-half,2*half,2*half)
        c.fillStyle="#edfff9";c.fillRect(x-half,y-half,2*half,2)
      }
      c.globalAlpha=1
    }else if(graph){
      const points=Array.from(a,(_,i)=>{
        const phi=2.399963*i,r=Math.sqrt((i+1)/a.length)
        return [Math.cos(phi)*r*570,Math.sin(phi)*r*317]
      })
      c.lineWidth=world.edges.length>500?.5:1.5
      for(const [x,y] of world.edges){
        c.strokeStyle=a[x]&&a[y]?"#448884":"#243e4e"
        c.beginPath();c.moveTo(points[x][0],points[x][1])
        c.lineTo(points[y][0],points[y][1]);c.stroke()
      }
      const radius=Math.max(3,Math.min(14,110/Math.sqrt(a.length)))
      points.forEach(([x,y],i)=>{
        c.fillStyle=color(i);c.beginPath();c.arc(x,y,radius,0,2*Math.PI);c.fill()
        c.strokeStyle="#6193a5";c.lineWidth=1;c.stroke()
      })
    }else{
      // A flat plane: the whole 2D world, or one cut through a 3D world.
      let h=world.shape[0], w=world.shape[1], index=(k:number)=>k
      if(volume){
        const [Z,Y,W]=dims, cut=Math.min(layer,depth-1)
        h=axis==="z"?Y:Z; w=axis==="x"?Y:W
        index=k=>{const r=Math.floor(k/w),q=k%w
          return axis==="z"?cut*Y*W+r*W+q:axis==="y"?r*Y*W+cut*W+q:r*Y*W+q*W+cut}
      }
      const s=Math.min(1280/w,720/h)
      for(let k=0;k<w*h;k++){
        const i=index(k)
        c.fillStyle=field&&!differs(i)?shade(i):color(i)
        c.fillRect((k%w-w/2)*s,(Math.floor(k/w)-h/2)*s,Math.max(1,s-1),Math.max(1,s-1))
      }
    }
  },[world,frame,base,cam,axis,layer,turning,depth,volume,field,graph])

  return <div>
    <div className="lens">
      <canvas width="1280" height="720" ref={ref} tabIndex={0} role="img"
        data-frame={frame?checksum(frame):""}
        aria-label={`${label}。唯讀畫面，拖曳或方向鍵移動與旋轉，加減鍵縮放`}
        onKeyDown={e=>{
          const step=e.key==="ArrowLeft"?[-30,0]:e.key==="ArrowRight"?[30,0]:
            e.key==="ArrowUp"?[0,-30]:e.key==="ArrowDown"?[0,30]:null
          if(step){e.preventDefault();move(step[0],step[1])}
          if(e.key==="+"||e.key==="=")scale(2)
          if(e.key==="-")scale(.5)
          if(e.key==="0")C(HOME)
        }}
        onPointerDown={e=>{drag.current=[e.clientX,e.clientY];e.currentTarget.setPointerCapture(e.pointerId)}}
        onPointerMove={e=>{
          if(!drag.current)return
          const ratio=turning?1:1280/e.currentTarget.clientWidth
          const [x,y]=drag.current
          drag.current=[e.clientX,e.clientY]
          move((e.clientX-x)*ratio,(e.clientY-y)*ratio)
        }}
        onLostPointerCapture={()=>{drag.current=null}}/>
    </div>
    <div className="row viewbar">
      <span className="legend">{field?"濃度（8 位元顯示值）":"開啟"}</span>
      {base&&<span className="legend hot">與基準步不同</span>}
      {volume&&<>
        <select aria-label="切片軸" value={axis} onChange={e=>{X(e.target.value);L(0)}}>
          <option value="">3D 旋轉</option>
          {["z","y","x"].map(k=><option key={k} value={k}>切片 {k.toUpperCase()}</option>)}
        </select>
        {axis?<select aria-label="切片" value={layer} onChange={e=>L(+e.target.value)}>
          {Array.from({length:depth},(_,i)=><option key={i} value={i}>{axis.toUpperCase()} = {i}</option>)}
        </select>:<select aria-label="視角" value="" onChange={e=>{
          const [yaw,pitch]=VIEWS[e.target.value];C(c=>({...c,yaw,pitch}))}}>
          <option value="" disabled>視角</option>
          {Object.keys(VIEWS).map(k=><option key={k}>{k}</option>)}
        </select>}
      </>}
      <div className="row tools">
        <button aria-label="縮小" onClick={()=>scale(.5)}>−</button>
        <button title="視角重設" onClick={()=>C(HOME)}>{cam.zoom}×</button>
        <button aria-label="放大" onClick={()=>scale(2)}>＋</button>
      </div>
    </div>
    {graph&&<p className="note">節點位置只是畫面排版，不是世界的一部分，演化只看哪些節點相連。</p>}
  </div>
}
