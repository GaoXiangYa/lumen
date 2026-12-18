// The two panels follow the same prompt position. Reconstruct KV from one
// append per step and keep each layer independent, including partial traces.
function setupHistory() {
    const streams = {kv:new Map(), delta:new Map()};
    for (const event of data.events) {
        if (!event.state) continue;
        const map = streams[event.state.kind];
        if (!map.has(event.layer)) map.set(event.layer,[]);
        map.get(event.layer)[event.position] = event;
    }
    if (!streams.kv.size && !streams.delta.size) return;
    $("views").hidden = false;
    const last = groups.size-1;
    const position = () => +$("pos").value;
    const graphFoot = $("foot").textContent;
    const series = kind => streams[kind].get(+$(kind+"Layer").value);
    const head = kind => +$(kind+"Head").value;
    let timer, difference=false, selected=0;
    const scales = {};

    // Use one range across positions. An unchanged cell keeps the same color.
    const diff = (x,y) => x==null || y==null ? null : x-y;
    function matrixAt(rows,t,h,change) {
        const m=rows[t].state.heads[h].matrix;
        if (!change || t===0) return m;
        const before=rows[t-1].state.heads[h].matrix;
        return m.map((row,i)=>row.map((x,j)=>diff(x,before[i][j])));
    }
    function calibrate(kind) {
        const rows=series(kind), h=head(kind);
        const measure=(name,row)=>{
            for (const x of row) scales[name]=Math.max(scales[name],Math.abs(x??0));
        };
        if (kind==="kv") {
            scales.k=scales.v=0;
            for (const e of rows) {
                const a=e.state.heads[h];
                measure("k",a.k);
                measure("v",a.v);
            }
        } else {
            scales.history=scales.matrix=scales.change=0;
            rows.forEach((e,t)=>{
                for (const row of e.state.history) measure("history",row);
                for (const row of e.state.heads[h].matrix) measure("matrix",row);
                for (const row of matrixAt(rows,t,h,true)) measure("change",row);
            });
        }
    }
    function box(cls,tag="div") {
        const n=document.createElement(tag);
        n.className=cls;
        return n;
    }
    function title(label,detail) {
        const n=box("sectionTitle");
        n.append(el("h3",label),el("small",detail));
        return n;
    }
    function metrics(...pairs) {
        const grid=box("metrics");
        for (const [label,value] of pairs) {
            const item=box("");
            item.append(el("small",label),el("b",value));
            grid.append(item);
        }
        return grid;
    }
    function cell(x,scale,label) {
        const n=box("cell","button");
        const color=x<0 ? [198,90,37] : [0,116,102];
        const f=Math.sqrt(Math.abs(x??0)/(scale||1));
        const rgb=[237,241,243].map((c,i)=>Math.round(c+(color[i]-c)*f));
        n.style.setProperty("--shade",x==null?"#c71f4a":"rgb("+rgb.join(",")+")");
        n.title=label+" = "+(x==null?"非有限值":fmt(x));
        n.setAttribute("aria-label",n.title);
        return n;
    }
    function strip(values,scale,label,onPick) {
        const row=box("heat");
        values.forEach((x,i)=>{
            const b=cell(x,scale,label+"["+i+"]");
            b.onclick=b.onfocus=()=>onPick(b.title);
            row.append(b);
        });
        return row;
    }
    const bytes = n => n.toLocaleString("en-US")+" B";
    function drawKV(body,rows,t,h) {
        const state=rows[t].state, page=state.page_tokens, offset=t%page;
        const step=8*state.heads.length*state.dim;
        body.append(metrics(["有效行数",t+" → "+(t+1)],["每步写入","+"+bytes(step)],["本层有效 KV",bytes(step*(t+1))]));
        body.append(title("第 "+Math.floor(t/page)+" 页 · 页内行 "+offset,(offset+1)+" / "+page+" 行"));
        const slots=box("pageSlots");
        // Very large pages use a proportional bar instead of one DOM node per slot.
        if (page>64) {
            const bar=box("","i");
            const pct=100*(offset+1)/page+"%";
            bar.style.background="linear-gradient(to right,#07675d "+pct+",#e3ecee "+pct+")";
            slots.append(bar);
        } else {
            for (let i=0;i<page;i++) slots.append(box(i<offset?"used":i===offset?"fresh":"","i"));
        }
        body.append(slots,el("p",(offset===0?"本步启用新页。":"本步沿用当前页。")+"每个位置追加一对 K、V，旧行保持不变。当前查询可读位置 0 至 "+t+"。"));
        const a=state.heads[h];
        body.append(title("已缓存的历史","每头展示 "+a.k.length+" / "+state.dim+" 维"));
        const labels=box("kvRow");
        labels.append(el("span","位置"),el("span","Key · 旋转后"),el("span","Value"));
        const grid=box("kvRows"), detail=box("readout");
        // Bound the live DOM even when the trace spans thousands of tokens.
        const start=Math.max(0,t-63);
        if (start) body.append(el("small","下方显示最近 64 行。回退时间轴可检查更早的行。"));
        function describe(i,label) {
            const e=rows[i], item=e.state.heads[h];
            detail.replaceChildren(el("b",label),el("div","位置 "+i+" · ID "+e.token+" · 第 "+Math.floor(i/page)+" 页 · 行 "+i%page),
                el("div","整头范数　K "+fmt(item.k_l2)+"　 V "+fmt(item.v_l2)));
        }
        for (let i=start;i<=t;i++) {
            const item=rows[i].state.heads[h];
            const row=box("kvRow"+(i===t?" fresh":"")+(i && i%page===0?" boundary":""));
            row.append(el("span",i+(i===t?" +":"")));
            for (const plane of ["k","v"])
                row.append(strip(item[plane],scales[plane],plane.toUpperCase(),label=>describe(i,label)));
            grid.append(row);
        }
        describe(t,"本步写入 · 点击色块检查元素");
        body.append(labels,grid,detail,el("p","虚线分隔不同页。K 用于与查询匹配，V 提供加权求和的内容。色块显示特征值，注意力权重需另行计算。"));
        grid.scrollTop=grid.scrollHeight;
    }
    function drawDelta(body,rows,t,h) {
        const s=rows[t].state, a=s.heads[h], w=s.history.length, side=a.matrix.length;
        const size=4*(s.channels*w+s.dim*s.dim*s.heads.length);
        body.append(metrics(["本层固定状态",bytes(size)],["衰减系数",fmt(a.decay)],["更新强度 β",fmt(a.beta)]));
        const heading=title("递推矩阵 S · "+s.dim+" × "+s.dim,"");
        const toggle=el("button","显示本步差值");
        toggle.className="toggle";
        toggle.setAttribute("aria-pressed",difference);
        toggle.onclick=()=>{ difference=!difference; drawPanel("delta"); body.querySelector(".toggle")?.focus(); };
        heading.lastChild.replaceWith(toggle);
        body.append(heading,el("p","左上 "+side+" × "+side+"，行是键特征，列是值特征。"+(difference?"颜色表示本步减上一步。":"颜色表示更新后的值。")));
        const area=box("flex"), grid=box("matrix"), sideBox=box("matrixSide"), detail=box("readout");
        grid.style.gridTemplateColumns="repeat("+side+",1fr)";
        const m=matrixAt(rows,t,h,difference);
        const previous=t ? rows[t-1].state.heads[h].matrix : null;
        function pick(i,j) {
            selected=i*side+j;
            const old=previous ? previous[i][j] : 0, now=a.matrix[i][j];
            const retained=old==null || a.decay==null ? null : Math.fround(Math.fround(old)*Math.fround(a.decay));
            const correction=diff(now==null ? null : Math.fround(now),retained);
            grid.querySelector(".picked")?.classList.remove("picked");
            grid.children[selected].classList.add("picked");
            detail.replaceChildren(el("b","S["+i+", "+j+"]　"+fmt(old)+" → "+fmt(now)),
                el("div","衰减后　"+fmt(retained)),el("div","写入修正 ≈ "+fmt(correction)),
                el("div","本步差值　"+fmt(diff(now,old))));
        }
        m.forEach((row,i)=>row.forEach((x,j)=>{
            const b=cell(x,difference?scales.change:scales.matrix,(difference?"ΔS":"S")+"["+i+","+j+"]");
            b.onclick=b.onfocus=()=>pick(i,j);
            grid.append(b);
        }));
        pick(Math.floor(selected/side),selected%side);
        sideBox.append(detail,el("p","整头矩阵 L2　"+fmt(a.l2)));
        area.append(grid,sideBox);
        body.append(area,el("p","选一个格子跟踪它。旧值先乘衰减系数，再加上由 β 调节的预测误差修正。初始矩阵为零。"));
        body.append(title("卷积窗口 · 从旧到新",w+" 行 × "+s.channels+" 通道"));
        if (!w) {
            body.append(el("p","卷积核宽度为 1，无需保存过去的投影。"));
            return;
        }
        const info=el("p","显示原始 QKV 投影的前 "+s.history[0].length+" 个通道。"+(t>=w?"本步移出位置 "+(t-w)+"。":"空位用零填充。"));
        s.history.forEach((values,i)=>{
            const pos=t-w+1+i, row=box("convRow"+(pos===t?" fresh":""));
            const label=pos<0?"零填充":"位置 "+pos;
            row.append(el("span",label),strip(values,scales.history,label+" · 通道",text=>info.textContent=text),
                el("span",pos===t?"写入":pos<0?"—":"保留"));
            body.append(row);
        });
        body.append(info);
    }
    function drawPanel(kind) {
        const body=$(kind+"Body"), rows=series(kind), t=position();
        body.replaceChildren();
        if (!rows?.[t]) {
            body.append(el("p",rows?"执行在本层状态写入前中止。":"本次没有记录该类型的层。可使用 --layers 4 同时跟踪两类状态。"));
            return;
        }
        (kind==="kv"?drawKV:drawDelta)(body,rows,t,head(kind));
        const jumpButton=el("button","查看 Layer "+rows[t].layer+" 的算子 %"+rows[t].id+" →");
        jumpButton.className="jump";
        jumpButton.onclick=()=>{
            $("layer").value=rows[t].layer;
            showLayer();
            jump(rows[t].id);
            switchView(false);
        };
        body.append(jumpButton);
    }
    function pause() {
        clearInterval(timer);
        timer=null;
        $("play").textContent="▶ 播放";
    }
    function refresh() {
        const t=position();
        $("scrub").value=t;
        $("progress").textContent="已处理 "+(t+1)+" / "+(last+1);
        $("prev").disabled=t===0;
        $("next").disabled=t===last;
        if (t===last) pause();
        $("tokens").replaceChildren();
        const start=Math.max(0,Math.min(t-5,last-10));
        for (let i=start;i<=Math.min(start+10,last);i++) {
            const b=box(i<t?"past":"","button");
            b.append(el("span","位置 "+i),"ID "+groups.get(i).values().next().value[0].token);
            b.setAttribute("aria-current",i===t);
            b.onclick=()=>seek(i);
            $("tokens").append(b);
        }
        const active=$("tokens").querySelector('[aria-current=true]');
        $("tokens").scrollLeft=active.offsetLeft-$("tokens").offsetLeft-($("tokens").clientWidth-active.offsetWidth)/2;
        drawPanel("kv");
        drawPanel("delta");
    }
    function seek(t,auto=false) {
        if (!auto) pause();
        $("pos").value=t;
        showPosition();
        refresh();
    }
    function chooseLayer(kind) {
        const select=$(kind+"Head"), old=select.value;
        select.replaceChildren();
        const count=series(kind)[0].state.heads.length;
        for (let h=0;h<count;h++) select.add(new Option((kind==="kv"?"KV 头 ":"值头 ")+h,h));
        if (old && +old<count) select.value=old;
        selected=0;
        calibrate(kind);
    }
    function switchView(show) {
        pause();
        $("layout").hidden=$("layerLabel").hidden=show;
        $("history").hidden=!show;
        $("stateView").setAttribute("aria-pressed",show);
        $("graphView").setAttribute("aria-pressed",!show);
        $("foot").textContent=show?"":graphFoot;
        if (show) {
            for (const kind of ["kv","delta"]) {
                if (streams[kind].has(+$("layer").value) && $(kind+"Layer").value!==$("layer").value) {
                    $(kind+"Layer").value=$("layer").value;
                    chooseLayer(kind);
                }
            }
            refresh();
        }
    }
    for (const kind of ["kv","delta"]) {
        const select=$(kind+"Layer");
        if (!streams[kind].size) {
            select.hidden=$(kind+"Head").hidden=true;
            continue;
        }
        for (const i of streams[kind].keys()) select.add(new Option("Layer "+i,i));
        chooseLayer(kind);
        select.onchange=()=>{chooseLayer(kind);drawPanel(kind);};
        $(kind+"Head").onchange=()=>{calibrate(kind);drawPanel(kind);};
    }
    $("scrub").max=last;
    $("scrub").oninput=()=>seek(+$("scrub").value);
    $("prev").onclick=()=>seek(position()-1);
    $("next").onclick=()=>seek(position()+1);
    $("pos").addEventListener("change",()=>{pause();if (!$("history").hidden) refresh();});
    $("play").disabled=last===0;
    $("play").onclick=()=>{
        if (timer) return pause();
        if (position()===last) seek(0);
        $("play").textContent="Ⅱ 暂停";
        timer=setInterval(()=>seek(position()+1,true),1300);
    };
    $("stateView").onclick=()=>switchView(true);
    $("graphView").onclick=()=>switchView(false);
    if (location.hash==="#state") switchView(true);
}
setupHistory();
