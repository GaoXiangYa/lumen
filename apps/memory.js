// Placements come from the C++ planner. Both alternatives have the same graph,
// lifetimes and scratch requests. Switching the view never reruns inference.
function setupMemory() {
    if (!data.complete || !current[0]?.memory) return;
    $("views").hidden=$("memoryView").hidden=false;
    const bytes=n=>n.toLocaleString("en-US")+" B";
    const label=n=>"%"+n.id+" "+n.op;
    const interval=(start,size)=>"["+start+", "+(start+size)+")";
    const fitName=s=>s==="best-fit"?"Best Fit":"First Fit";
    const config=current[0].memory;
    const scratchHelp={
        conv_qkv:"卷积后的 Q、K、V。归一化和更新各头时仍要读取。",
        delta:"单头预测误差修正。换头前清零，所有头顺序复用。",
        key_query:"旋转后的 K 写入缓存后，同址逐头处理 Q。",
        scores:"标准注意力的分数容量。当前只使用因果前缀，逐头复用。",
        flash_tile:"分块注意力重复使用的分数块，最多 32 个 FP32 元素。",
        wide:"本步额外需要 32 B 的连续临时空间。"
    };
    let example=false, exampleStep=5, savedAlignment;
    const step=()=>example?exampleStep:chosen;
    const go=i=>{
        if (example) { exampleStep=i; memoryPanel(); }
        else jump(i);
    };
    function setControls(plan) {
        const levels=[...new Set(plan.layouts.map(l=>l.alignment))].sort((a,b)=>a-b);
        $("memAlign").replaceChildren(...levels.map(a=>new Option(a+" B",a)));
        $("memAlign").value=plan.alignment;
        $("memFit").value=plan.strategy;
    }
    setControls(config);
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
    function timeline(nodes,layout) {
        const table=$("memTable"), count=nodes.length, t=step();
        table.style.setProperty("--steps",count);
        table.style.setProperty("--left",100*t/count+"%");
        table.style.setProperty("--right",100*(t+1)/count+"%");
        table.replaceChildren();
        const header=row(table,"div","节点 / 执行步骤","大小","字节区间 / 来源");
        for (const n of nodes) {
            const btn=el("button",n.id);
            btn.title=label(n);
            btn.setAttribute("aria-current",n.id===t);
            btn.onclick=()=>go(n.id);
            header.track.append(btn);
        }
        function lifetime(id,last,name,size,location,kind) {
            const {item,track}=row(table,"button",name,bytes(size),location);
            const bar=el("i","");
            bar.style.gridColumn=(id+1)+" / "+(last+2);
            if (kind) bar.classList.add(kind);
            if (id<=t && t<=last) bar.classList.add("active");
            if (id===t) {
                item.classList.add("now");
                bar.classList.add("now");
            }
            if (kind==="scratch") item.classList.add("scratchRow");
            item.setAttribute("aria-pressed",id===t);
            item.title=name+" · 产生于 %"+id+"，最后使用于 %"+last;
            item.onclick=()=>go(id);
            track.append(bar);
        }
        for (const n of nodes) {
            const m=n.memory, offsets=layout.offsets[n.id];
            const location=m.storage==="arena"?interval(offsets[0],m.bytes):m.storage==="input"?"外部输入":"保留输出";
            lifetime(n.id,m.last_use,label(n),m.bytes,location+(m.inplace_from?" ← %"+m.inplace_from:""),
                     m.inplace_from?"alias":m.storage==="arena"?"":"external");
            (m.scratch||[]).forEach((s,i)=>lifetime(n.id,n.id,"　↳ "+s.name,s.bytes,
                interval(offsets[i+1],s.bytes),"scratch"));
        }
    }
    function allocations(nodes,layout) {
        const t=step(), m=nodes[t].memory;
        const active=nodes.filter(n=>n.memory.storage==="arena" && n.id<=t &&
            n.memory.last_use>=t && m.inplace_from!==n.id);
        const items=active.map(n=>({id:n.id,name:"%"+n.id,offset:layout.offsets[n.id][0],
            size:n.memory.bytes,kind:n.id===t?"writing":""}));
        (m.scratch||[]).forEach((s,i)=>items.push({id:t,name:s.name,offset:layout.offsets[t][i+1],
            size:s.bytes,kind:"scratch"}));
        return items;
    }
    // Only the portion already reached by earlier steps was available for
    // reuse. The bars also show space that later steps will need.
    function gapsBefore(nodes,layout,t) {
        let end=0, cursor=0;
        const kept=[], gaps=[];
        for (const n of nodes.slice(0,t)) {
            const m=n.memory, offsets=layout.offsets[n.id];
            if (m.storage==="arena") {
                end=Math.max(end,offsets[0]+m.bytes);
                if (m.last_use>=t) kept.push([offsets[0],offsets[0]+m.bytes]);
            }
            (m.scratch||[]).forEach((s,i)=>{end=Math.max(end,offsets[i+1]+s.bytes);});
        }
        kept.sort((a,b)=>a[0]-b[0]);
        for (const [left,right] of [...kept,[end,end]]) {
            if (left>cursor) {
                const aligned=Math.ceil(cursor/layout.alignment)*layout.alignment;
                const usable=Math.max(0,left-aligned);
                gaps.push(interval(cursor,left-cursor)+(aligned===cursor?"":" 对齐后可用 "+bytes(usable)));
            }
            cursor=right;
        }
        return gaps.join("、") || "无";
    }
    function drawFit(nodes,layout,max,selected) {
        const box=el("div",""), bar=el("div",""), region=el("div","");
        box.className="memFitRow"+(selected?" selected":"");
        const select=()=>{ $("memFit").value=layout.strategy;memoryPanel(); };
        const btn=el("button",fitName(layout.strategy));
        btn.className="fitLabel";
        btn.setAttribute("aria-pressed",selected);
        btn.onclick=select;
        bar.className="arenaBar";
        bar.style.width=100*layout.arena_bytes/max+"%";
        bar.setAttribute("aria-label",fitName(layout.strategy)+" 工作区");
        bar.onclick=select;
        for (const a of allocations(nodes,layout)) {
            const pct=100*a.size/layout.arena_bytes;
            const b=el("button",pct>17?a.name+" · "+bytes(a.size):pct>6?a.name:"");
            b.title=a.name+" · "+interval(a.offset,a.size)+" · "+bytes(a.size);
            b.setAttribute("aria-label",b.title);
            b.style.left=100*a.offset/layout.arena_bytes+"%";
            b.style.width=pct+"%";
            b.className=a.kind;
            b.onclick=e=>{
                e.stopPropagation();
                $("memFit").value=layout.strategy;
                go(a.id);
            };
            bar.append(b);
        }
        region.append(bar);
        box.append(btn,region,el("strong",bytes(layout.arena_bytes)));
        $("memCompare").append(box);
    }
    function restoreModel() {
        example=false;
        setControls(config);
        [$("memAlign").value,$("memFit").value]=savedAlignment;
    }
    memoryPanel=(show=true)=>{
        if (!show) {
            if (example) restoreModel();
            $("posLabel").hidden=!live;
            return;
        }
        $("layerLabel").hidden=example;
        $("posLabel").hidden=example || !live;
        const nodes=example?data.lesson:groups.get(0).get(current[0].layer);
        const t=step(), n=nodes[t], m=n.memory, plan=nodes[0].memory;
        const alignment=+$("memAlign").value;
        const pair=plan.layouts.filter(l=>l.alignment===alignment);
        const layout=pair.find(l=>l.strategy===$("memFit").value);
        const baseline=plan.layouts.find(l=>l.strategy===layout.strategy && l.alignment===4);
        const active=allocations(nodes,layout);
        const liveBytes=active.reduce((sum,v)=>sum+v.size,0);
        const scratch=(m.scratch||[]).reduce((sum,v)=>sum+v.bytes,0);
        const extra=layout.arena_bytes-baseline.arena_bytes;
        $("memSource").textContent=example?"课堂例图 · 与模型独立":
            (live?"执行配置":"模型配置")+" · "+fitName(plan.strategy)+" / "+plan.alignment+" B";
        $("memExample").textContent=example?"返回模型":"试试双空隙例图";
        $("memFacts").replaceChildren();
        for (const [name,num,help] of [
            ["独立分配总量",plan.separate_bytes,"含各步 Scratch"],
            ["同时存活峰值",plan.peak_live_bytes,"同址交接只计一次"],
            ["本层工作区",layout.arena_bytes,"相对 4 B 对齐 "+(extra>0?"+":"")+bytes(extra)],
            ["当前占用",liveBytes,"其中 Scratch "+bytes(scratch)]]) {
            const box=el("div","");
            box.append(el("small",name),el("b",bytes(num)),el("small",help));
            $("memFacts").append(box);
        }
        $("memFacts").lastChild.className="accent";
        $("memPrev").disabled=t===0;
        $("memNext").disabled=t===nodes.length-1;
        $("memJump").hidden=example;
        $("memStep").textContent=(example?"例图":"Layer "+n.layer)+" · "+label(n);
        $("memCompare").replaceChildren();
        const max=Math.max(...pair.map(l=>l.arena_bytes));
        for (const l of pair) drawFit(nodes,l,max,l===layout);
        const where=m.storage==="arena"?interval(layout.offsets[t][0],m.bytes):
            m.storage==="input"?"外部输入":"保留输出";
        const inputs=n.inputs.length?"读取 "+n.inputs.map(i=>"%"+i).join("、")+"　":"";
        const info=inputs+"%"+t+" → "+where+"　最后使用 %"+m.last_use;
        const why=m.inplace_from?"原地接替 %"+m.inplace_from+"，旧值在本步用完。":
            m.storage==="input"?"只读借用外部输入。":
            m.storage==="output"?"直接写入保留输出。":
            layout.strategy==="first-fit"?"First Fit 从低地址起，取对齐后第一个放得下的空隙。":
            "Best Fit 取对齐后剩余空间最小的可用空隙，平局取低地址。";
        const detail=$("memDetail");
        detail.replaceChildren(el("b",info),el("div",why));
        if (m.storage==="arena" && !m.inplace_from)
            detail.append(el("small","写入前已分配范围内的空隙　"+gapsBefore(nodes,layout,t)));
        const ending=active.filter(a=>a.kind==="scratch" || nodes[a.id].memory.last_use===t).map(a=>a.name);
        detail.append(el("small","工作区占用者　"+(active.map(a=>a.name+" ("+bytes(a.size)+")").join("、")||"无")+
          (ending.length?" · 步末可回收 "+ending.join("、"):"")));
        for (const a of active.filter(a=>a.kind==="scratch"))
            detail.append(el("small",a.name+" "+interval(a.offset,a.size)+" · "+scratchHelp[a.name]));
        const firstDiff=pair[0].offsets.findIndex((v,i)=>v.some((x,j)=>x!==pair[1].offsets[i][j]));
        const diff=pair[0].arena_bytes-pair[1].arena_bytes;
        let comparison=firstDiff<0?"两种策略在该对齐下的所有区间一致。":
            "布局从 %"+firstDiff+" 开始不同。"+(diff===0?"两种策略所需容量相同。":
                (diff>0?"Best Fit":"First Fit")+" 少用 "+bytes(Math.abs(diff))+"。");
        if (example && t===5 && alignment===4)
            comparison="第 5 步有两个空隙 [0, 32) 和 [40, 56)。First Fit 把 E 放进前者，32 B 的 Scratch 只能追加。Best Fit 把 E 放进后者，正好留下前者给 Scratch。";
        else if (!example && firstDiff<0) comparison+=" 可切换双空隙例图查看不同选择。";
        const contrast=el("div",comparison);
        contrast.className="contrast";
        if (firstDiff>=0 && t!==firstDiff) {
            const jumpToDiff=el("button","查看首个差异 → %"+firstDiff);
            jumpToDiff.className="link";
            jumpToDiff.onclick=()=>go(firstDiff);
            contrast.append(" ",jumpToDiff);
        }
        detail.append(contrast);
        timeline(nodes,layout);
    };
    $("memPrev").onclick=()=>go(step()-1);
    $("memNext").onclick=()=>go(step()+1);
    $("memAlign").onchange=$("memFit").onchange=()=>memoryPanel();
    $("memExample").onclick=()=>{
        if (example) restoreModel();
        else {
            example=true;
            savedAlignment=[$("memAlign").value,$("memFit").value];
            exampleStep=5;
            setControls(data.lesson[0].memory);
        }
        memoryPanel();
    };
    $("memJump").onclick=()=>showPanel("graph");
    $("memoryView").onclick=()=>showPanel("memory");
    if (data.kind==="memory" || location.hash==="#memory") showPanel("memory");
}
setupMemory();
