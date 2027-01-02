import {useEffect, useState} from "react"

/** Every request is a GET. The observatory has no way to write research state. */
export class Refused extends Error {
  constructor(public status:number, message:string){super(message)}
}
export async function get<T=any>(url:string, signal?:AbortSignal):Promise<T>{
  const res=await fetch(url,{signal})
  if(!res.ok){
    let detail=""
    try{detail=(await res.json()).detail}catch{/* not JSON */}
    throw new Refused(res.status,detail||`伺服器回應 ${res.status}`)
  }
  return res.json()
}
export const why=(error:unknown)=>error instanceof Refused?error.message:"無法連到本機服務"

/** Polled data keeps its last good value, with the time it arrived and whether it is still fresh. */
export function usePoll<T>(url:string|null, every=5000){
  const [state,S]=useState<{data:T|null,at:number|null,error:string|null}>({data:null,at:null,error:null})
  useEffect(()=>{
    if(!url)return
    const c=new AbortController()
    let timer:number
    S({data:null,at:null,error:null})
    const run=()=>get<T>(url,c.signal).then(data=>S({data,at:Date.now(),error:null}))
      .catch(e=>{if(!c.signal.aborted)S(s=>({...s,error:why(e)}))})
      .finally(()=>{if(!c.signal.aborted&&every)timer=window.setTimeout(run,every)})
    run()
    return ()=>{c.abort();clearTimeout(timer)}
  },[url,every])
  return state
}

export const clock=(ms:number)=>new Date(ms).toLocaleString("zh-TW",{hour12:false})
export const fileUrl=(name:string)=>"/api/history/file?name="+encodeURIComponent(name)
export const num=(n:number)=>n.toLocaleString("en-US")
export const GiB=(n:number)=>(n/1024**3).toFixed(1)+" GiB"
