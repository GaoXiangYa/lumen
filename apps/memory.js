// Lifetimes include both the producing instruction and the final read.
// Show a granted in-place transfer once, under the new owner's ID.
function setupMemory() {
    if (!data.complete || !current[0]?.memory) return;
    $("views").hidden=$("memoryView").hidden=false;
    const bytes=n=>n.toLocaleString("en-US")+" B";
    const label=n=>"%"+n.id+" "+n.op;
    const locationOf=m=>m.storage==="arena" ?
        "["+m.offset+", "+(m.offset+m.bytes)+")" : m.storage==="input"?"外部输入":"保留输出";
    function row(container,tag,name,amount,storage) {
        const item=el(tag,""), track=el("span","");
        item.className="memRow";
        track.className="track";
        const count=el("span",amount);
        count.className="count";
        item.append(el("span",name),track,count,el("span",storage));
        container.append(item);
        return {item,track};
    }
    function timeline(nodes) {
        const table=$("memTable"), count=nodes.length;
        table.style.setProperty("--steps",count);
        table.style.setProperty("--left",100*chosen/count+"%");
        table.style.setProperty("--right",100*(chosen+1)/count+"%");
        table.replaceChildren();
        const header=row(table,"div","节点 / 执行步骤","大小","字节区间 / 来源");
        for (const n of nodes) {
            const btn=el("button",n.id);
            btn.title=label(n);
            btn.setAttribute("aria-current",n.id===chosen);
            btn.onclick=()=>jump(n.id);
            header.track.append(btn);
        }
        for (const n of nodes) {
            const m=n.memory;
            const text=locationOf(m)+(m.inplace_from?" ← %"+m.inplace_from:"");
            const {item,track}=row(table,"button",label(n),bytes(m.bytes),text);
            const bar=el("i","");
            bar.style.gridColumn=(n.id+1)+" / "+(m.last_use+2);
            if (m.storage!=="arena") bar.classList.add("external");
            if (m.inplace_from) bar.classList.add("alias");
            if (n.id<=chosen && chosen<=m.last_use) bar.classList.add("active");
            if (n.id===chosen) {
                item.classList.add("now");
                bar.classList.add("now");
            }
            item.setAttribute("aria-pressed",n.id===chosen);
            item.title=label(n)+" · 产生于 %"+n.id+"，最后使用于 %"+m.last_use;
            item.onclick=()=>jump(n.id);
            track.append(bar);
        }
    }
    memoryPanel=()=>{
        const nodes=groups.get(0).get(current[0].layer);
        const n=nodes[chosen], m=n.memory, plan=nodes[0].memory;
        const active=nodes.filter(v=>v.memory.storage==="arena" && v.id<=chosen &&
            v.memory.last_use>=chosen && m.inplace_from!==v.id);
        const liveBytes=active.reduce((sum,v)=>sum+v.memory.bytes,0);
        $("memFacts").replaceChildren();
        for (const [name,num,help] of [
            ["独立分配总量",plan.separate_bytes,"每个临时值各占一段"],
            ["同时存活峰值",plan.peak_live_bytes,"同址交接只计一次"],
            ["本层工作区",plan.arena_bytes,"含放置时的空隙"],
            ["当前占用",liveBytes,"可用 "+bytes(plan.arena_bytes-liveBytes)]]) {
            const box=el("div","");
            box.append(el("small",name),el("b",bytes(num)),el("small",help));
            $("memFacts").append(box);
        }
        $("memFacts").lastChild.className="accent";
        $("memPrev").disabled=chosen===0;
        $("memNext").disabled=chosen===nodes.length-1;
        $("memStep").textContent="Layer "+n.layer+" · "+label(n);
        $("memEnd").textContent=bytes(plan.arena_bytes);
        $("memArena").replaceChildren();
        for (const v of active) {
            const a=v.memory, pct=100*a.bytes/plan.arena_bytes;
            const b=el("button",pct>12?"%"+v.id+" · "+bytes(a.bytes):pct>5?"%"+v.id:"");
            b.title=label(v)+" · "+locationOf(a);
            b.setAttribute("aria-label",b.title);
            b.style.left=100*a.offset/plan.arena_bytes+"%";
            b.style.width=pct+"%";
            if (v.id===chosen) b.className="writing";
            b.onclick=()=>jump(v.id);
            $("memArena").append(b);
        }
        let why;
        if (m.inplace_from) {
            why="原地接替 %"+m.inplace_from+"。算子允许覆盖首输入，宽度相同，旧值在这一步用完。";
        } else if (m.storage==="input") {
            why="输入来自词嵌入或上一层，只读借用。工作区尚未写入。";
        } else if (m.storage==="output") {
            why="直接写入本层保留的输出缓冲区，切换到下一层后仍可读取。";
        } else {
            const old=nodes.filter(v=>v.memory.storage==="arena" && v.memory.last_use<chosen &&
                v.memory.offset<m.offset+m.bytes && m.offset<v.memory.offset+v.memory.bytes);
            why=old.length?"复用已结束的 "+old.map(v=>"%"+v.id).join("、")+" 所占区域（可部分重叠）。":"从低地址开始，放入第一个足够大的连续空隙。";
            if (m.offset && active.every(v=>v.memory.offset>0))
                why+=" 起始空隙仅 "+bytes(Math.min(...active.map(v=>v.memory.offset)))+"，放不下 "+bytes(m.bytes)+"。";
        }
        const inputs=n.inputs.length?"读取 "+n.inputs.map(i=>"%"+i).join("、")+"　":"";
        const info=inputs+"%"+n.id+" → "+locationOf(m)+"　最后使用 %"+m.last_use;
        const ending=active.filter(v=>v.memory.last_use===chosen).map(v=>"%"+v.id);
        const owners=active.map(v=>"%"+v.id+" ("+bytes(v.memory.bytes)+")").join("、");
        const release=ending.length?" · 步末可回收 "+ending.join("、"):"";
        $("memDetail").replaceChildren(el("b",info),el("div",why),
            el("small","工作区占用者　"+(owners||"无")+release));
        timeline(nodes);
    };
    $("memPrev").onclick=()=>jump(chosen-1);
    $("memNext").onclick=()=>jump(chosen+1);
    $("memJump").onclick=()=>showPanel("graph");
    $("memoryView").onclick=()=>showPanel("memory");
    if (data.kind==="memory" || location.hash==="#memory") showPanel("memory");
}
setupMemory();
