const {decode,overlap}=require('./localize.js')
const assert=require('node:assert/strict')
const data=new Float32Array(5250)
function put(i,k,score){
 for(const [j,v] of [8,50,30,36].entries())data[j*525+i]=v
 data[(4+k)*525+i]=score
}
put(0,0,.8);put(1,0,.9);put(2,2,.85)
const boxes=decode(data,.25)
assert.equal(boxes.length,2)
assert.equal(boxes[0].l,0)
assert.equal(boxes[1].label,'Patches')
assert.equal(overlap(boxes[0],boxes[1]),1)
assert.equal(decode(data,.95).length,0)
assert.throws(()=>decode([],0.25))
