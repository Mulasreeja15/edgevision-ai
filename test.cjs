const assert=require('node:assert/strict'),fs=require('fs'),nodes={}
global.document={querySelector:id=>nodes[id]??={selectedIndex:0,value:id==='#limit'?3:70,getContext:()=>({createImageData:()=>({data:new Uint8ClampedArray(480*384*4)}),putImageData(){},strokeRect(){}})}}
require('node:vm').runInThisContext(fs.readFileSync('model.js','utf8')+fs.readFileSync('app.js','utf8'))
assert.equal(hits,560)
for(let i=0;i<3;i++){document.querySelector('#sample').selectedIndex=i;draw();assert.equal(pred[i].length,80);assert.deepEqual(document.querySelector('#counts').textContent.match(/\d+/g).map(Number),[[2,1],[1,3],[0,0]][i])}
document.querySelector('#cutoff').value=100;draw();assert.equal(document.querySelector('#counts').textContent,'Flagged tiles · 0 scratch / 0 pit')

document.querySelector('#best').onclick()
assert.equal(model.stats[model.best].tp+model.stats[model.best].fn,400)
assert.ok(document.querySelector('#metrics').textContent.includes('recall'))