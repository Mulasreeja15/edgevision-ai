(()=>{
const labels=["Crazing", "Inclusion", "Patches", "Pitted surface", "Rolled-in scale", "Scratches"], matrix=[[44, 0, 0, 1, 0, 0], [0, 41, 1, 2, 0, 1], [0, 0, 45, 0, 0, 0], [2, 0, 0, 43, 0, 0], [0, 0, 1, 0, 44, 0], [0, 1, 0, 1, 0, 43]]
const pick=document.getElementById('surface')
labels.forEach((s,i)=>pick.add(new Option(s,i)))
pick.onchange=()=>{
 const i=pick.selectedIndex,row=matrix[i]
 const misses=row.map((v,j)=>v&&i!==j?v+' as '+labels[j]:null).filter(Boolean)
 document.getElementById('activation').src='maps/'+['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches'][i]+'.png'
 document.getElementById('errors').textContent=row[i]+' of 45 classified correctly. '+(misses.length?'Errors · '+misses.join(', ')+'. ':'')+'Grad-CAM shows where the classifier focused on one correct example. Brighter areas had more influence.'
}
pick.onchange()
})()
