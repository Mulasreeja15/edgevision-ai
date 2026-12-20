(()=>{
const input=document.querySelector('#steelImage'),out=document.querySelector('#steelResult')
let session
input.onchange=async()=>{
 const file=input.files[0]
 if(!file)return
 out.textContent='Reading image locally…'
 input.disabled=true
 try{
  if(file.size>8388608||!['image/jpeg','image/png'].includes(file.type))throw Error('Choose a PNG or JPEG under 8 MB.')
  const image=await createImageBitmap(file)
  const cv=document.querySelector('#steelPreview')
  cv.hidden=false
  const ctx=cv.getContext('2d')
  ctx.imageSmoothingQuality='high'
  ctx.drawImage(image,0,0,64,64)
  image.close()
  const pix=ctx.getImageData(0,0,64,64).data
  const data=Float32Array.from({length:4096},(_,i)=>(.299*pix[4*i]+.587*pix[4*i+1]+.114*pix[4*i+2])/255)
  out.textContent='Loading the quantized classifier…'
  ort.env.wasm.numThreads=1
  session??=await ort.InferenceSession.create('runtime/compact.onnx',{executionProviders:['wasm']})
  const result=await session.run({image:new ort.Tensor('float32',data,[1,1,64,64])})
  const scores=Array.from(result.logits.data)
  const labels=['Crazing','Inclusion','Patches','Pitted surface','Rolled-in scale','Scratches']
  const probs=scores.map(x=>Math.exp(x-Math.max(...scores)))
  const total=probs.reduce((a,b)=>a+b,0)
  out.replaceChildren()
  labels.map((label,i)=>[label,probs[i]/total]).sort((a,b)=>b[1]-a[1]).slice(0,3).forEach(([label,p])=>{
   const line=document.createElement('div')
   line.textContent=label+' · '+(100*p).toFixed(1)+'%'
   const meter=document.createElement('progress')
   meter.max=1;meter.value=p;meter.setAttribute('aria-label',label)
   line.append(meter);out.append(line)
  })
 }catch(e){out.textContent=e.message.startsWith('Choose')?e.message:'Could not run the classifier. Check the image and serve the project over HTTP with runtime assets installed.';console.error(e)}
 finally{input.disabled=false}
}
})()
