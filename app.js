const $=s=>document.querySelector(s)
const sum=a=>a.reduce((x,y)=>x+y,0)
function predict(tile){
 const mean=sum(tile)/tile.length,d=tile.map(v=>mean-v)
 let mass=1e-8,x=0,y=0,xx=0,yy=0,xy=0
 d.forEach((v,i)=>{let m=Math.max(v-20,0)**2,u=i%24,w=Math.floor(i/24);mass+=m;x+=u*m;y+=w*m;xx+=u*u*m;yy+=w*w*m;xy+=u*w*m})
 x/=mass;y/=mass;xx=xx/mass-x*x;yy=yy/mass-y*y;xy=xy/mass-x*y
 let f=[Math.max(...d),Math.sqrt(sum(d.map(x=>x*x))/576),100*d.filter(x=>x>25).length/576,100*Math.hypot(xx-yy,2*xy)/(xx+yy+1e-6)]
 let z=model.w.map((w,i)=>sum(w.map((v,j)=>v*f[j]))+model.b[i]),m=Math.max(...z)
 return [z.indexOf(m),1/sum(z.map(v=>Math.exp(v-m)))]
}
const pred=model.demo.map(a=>a.map(predict))
function draw(){
 const g=$('#scan').getContext('2d'),s=$('#sample').selectedIndex,c=+$('#cutoff').value,counts=[0,0,0]
 $('#score').textContent=c+'%'
 const m=model.stats[c]
 $('#metrics').textContent='Test set · '+m.fp+' false alarms, '+m.fn+' missed defects. Precision '+(100*m.precision).toFixed(1)+'%, recall '+(100*m.recall).toFixed(1)+'%, F1 '+m.f1.toFixed(3)+'.'
 const pixels=g.createImageData(480,384)
 model.demo[s].forEach((tile,i)=>tile.forEach((v,j)=>{
 let p=(Math.floor(i/10)*48+Math.floor(j/24)*2)*480+(i%10)*48+(j%24)*2
 for(let q of [p,p+1,p+480,p+481])pixels.data.set([v,v+3,v+8,255],q*4)
 }))
 g.putImageData(pixels,0,0)
 pred[s].forEach(([k,p],i)=>{
 if(k===0||p<c/100)return
 counts[k]++
 if(!$('#overlay').checked)return
 g.strokeStyle='#201c35';g.lineWidth=6;g.strokeRect(i%10*48+3,Math.floor(i/10)*48+3,42,42)
 g.strokeStyle=k===1?'#ccafff':'#ffda6c';g.lineWidth=3;g.strokeRect(i%10*48+3,Math.floor(i/10)*48+3,42,42)
 })
 $('#counts').textContent='Flagged tiles · '+counts[1]+' scratch / '+counts[2]+' pit'
}
$('#best').textContent='Use validation threshold ('+model.best+'%)'
$('#best').onclick=()=>{$('#cutoff').value=model.best;draw()}
$('#sample').onchange=$('#cutoff').oninput=$('#overlay').onchange=draw
draw()
const hits=sum(model.cm.map((r,i)=>r[i]))
$('#accuracy').textContent='Synthetic test accuracy · '+(hits/6).toFixed(1)+'% ('+hits+'/600 before thresholding)'
$('#matrix').textContent='Correct predictions out of 200 per class · '+['Clean','Scratch','Pit'].map((x,i)=>x+' '+model.cm[i][i]).join(' / ')


$('#matrix').innerHTML='<table><caption>Test tiles by prediction</caption><thead><tr><th>Actual / predicted</th><th>Clean</th><th>Scratch</th><th>Pit</th></tr></thead><tbody>'+model.cm.map((r,i)=>'<tr><th>'+['Clean','Scratch','Pit'][i]+'</th>'+r.map(n=>'<td>'+n+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
