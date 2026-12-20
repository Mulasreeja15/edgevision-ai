// YOLO11 emits 525 candidate boxes for a 160-pixel square, with six class scores.
(()=>{
const labels=['Crazing','Inclusion','Patches','Pitted surface','Rolled-in scale','Scratches']
function overlap(a,b){
 const w=Math.max(0,Math.min(a.r,b.r)-Math.max(a.l,b.l))
 const h=Math.max(0,Math.min(a.b,b.b)-Math.max(a.t,b.t))
 const area=x=>(x.r-x.l)*(x.b-x.t)
 return w*h/(area(a)+area(b)-w*h||1)
}
function decode(values,minimum){
 const boxes=[],n=values.length/10
 if(n!==525)throw Error('Unexpected detector output')
 for(let i=0;i<n;i++){
  let k=0
  for(let j=1;j<6;j++)if(values[(4+j)*n+i]>values[(4+k)*n+i])k=j
  const score=values[(4+k)*n+i]
  if(score<minimum)continue
  const x=values[i],y=values[i+n],w=values[i+n*2]/2,h=values[i+n*3]/2
  const box={label:labels[k],score,l:Math.max(0,x-w),t:Math.max(0,y-h),r:Math.min(160,x+w),b:Math.min(160,y+h)}
  if(box.r>box.l&&box.b>box.t)boxes.push(box)
 }
 const kept=[]
 for(const b of boxes.sort((a,b)=>b.score-a.score)){
  if(!kept.some(a=>a.label===b.label&&overlap(a,b)>.45))kept.push(b)
 }
 return kept
}
if(typeof module!=='undefined'){module.exports={decode,overlap};return}
const el=id=>document.getElementById(id)
const surface=el('locations'),ctx=surface.getContext('2d'),status=el('boxStatus')
let session,base,predictions,boxes
const paint=()=>{
 if(!predictions)return
 const min=+el('minScore').value
 el('minLabel').textContent=min+'%'
 boxes=decode(predictions,min/100)
 ctx.putImageData(base,0,0)
 boxes.forEach((b,i)=>{
  const x=3*b.l,y=3*b.t,w=3*(b.r-b.l),h=3*(b.b-b.t)
  ctx.strokeStyle='#221531';ctx.lineWidth=6;ctx.strokeRect(x,y,w,h)
  ctx.strokeStyle='#d4baff';ctx.lineWidth=3;ctx.strokeRect(x,y,w,h)
  const tx=Math.min(446,x),ty=Math.min(452,y)
  ctx.fillStyle='#261244';ctx.fillRect(tx,ty,32,26);ctx.fillStyle='#fff'
  ctx.font='bold 17px sans-serif';ctx.fillText(String(i+1),tx+6,ty+19)
 })
 status.textContent=boxes.length?boxes.map((b,i)=>(i+1)+'. '+b.label+' · '+Math.round(100*b.score)+'%').join('   /   '):'No boxes above this threshold. This does not confirm a defect-free surface.'
}
el('minScore').oninput=paint
const samples = document.querySelectorAll('[data-photo]')
samples.forEach(button => {
 button.onclick = async () => {
  const input = el('boxFile')
  if (input.disabled) return
  samples.forEach(b => b.disabled = true)
  input.disabled = true
  try {
   const name = button.dataset.photo + '.jpg'
   const response = await fetch('docs/' + name)
   if (!response.ok) throw Error('Sample unavailable')
   const files = new DataTransfer()
   files.items.add(new File([await response.blob()],name,{type:'image/jpeg'}))
   input.files = files.files
   await input.onchange({target:input})
  } catch {
   status.textContent = 'Could not load sample. Serve the demo over HTTP or choose a local image.'
  } finally {
   input.disabled = false
   samples.forEach(b => b.disabled = false)
  }
 }
})
el('boxFile').onchange=async event=>{
 const file=event.target.files[0]
 if(!file)return
 el('boxControls').hidden=true
 predictions=null
 status.textContent='Running the local detector…'
 event.target.disabled=true
 try{
  if(file.size>8388608||!['image/png','image/jpeg'].includes(file.type))throw Error('Choose a PNG or JPEG up to 8 MB.')
  const image=await createImageBitmap(file)
  if(image.width!==image.height){image.close();throw Error('Crop the steel image to a square to preserve box geometry.')}
  ctx.drawImage(image,0,0,480,480)
  base=ctx.getImageData(0,0,480,480)
  const tmp=document.createElement('canvas')
  tmp.width=tmp.height=160
  const temp=tmp.getContext('2d')
  temp.drawImage(image,0,0,160,160);image.close()
  const pixels=temp.getImageData(0,0,160,160).data
  const data=Float32Array.from({length:76800},(_,i)=>pixels[4*(i%25600)+Math.floor(i/25600)]/255)
  ort.env.wasm.numThreads=1
  session??=await ort.InferenceSession.create('runtime/detector.onnx',{executionProviders:['wasm']})
  const result=await session.run({[session.inputNames[0]]:new ort.Tensor('float32',data,[1,3,160,160])})
  predictions=result[session.outputNames[0]].data
  el('boxControls').hidden=false
  paint()
 }catch(e){
  status.textContent=/^(Choose|Crop)/.test(e.message)?e.message:'Detector unavailable. For a local checkout, run the detector export in the README first.'
  console.error(e)
 }finally{event.target.disabled=false}
}
})()
