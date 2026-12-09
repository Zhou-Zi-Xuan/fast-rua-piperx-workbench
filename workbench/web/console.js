"use strict";
const $ = id => document.getElementById(id);
const roles = ["over_shoulder", "wrist"];
const modes = {preview:"规划预检",execute:"实机执行",home:"回 home",check:"设备检查",external:"命令行会话占用"};
const statuses = {running:"运行中",stopped:"已停止",error:"异常结束",preflight_passed:"首步预检通过",model_finished:"模型宣告结束",turn_limit:"达到轮次上限",action_limit:"达到动作上限",home_reached:"已到达零位",check_passed:"检查通过",unknown:"无结束记录",interrupted:"监督服务已中断"};
const owner = sessionStorage.getItem("piperx-page") || crypto.randomUUID();
sessionStorage.setItem("piperx-page",owner);
let active = null, run = "", record = null, pinnedTurn = 0, view = "live", live = null;
let frameAt = 0, currentObs = "", chosenFiles = {}, lastReview = "", lastDetail = "", pending = false;
let selectedVersion = 0, lastRaw = "", rawVersion = 0;
const cameras = {};
const text = (id, value) => { $(id).textContent = value; };
function node(tag, value, cls) {
  const el = document.createElement(tag);
  if (value != null) el.textContent = value;
  if (cls) el.className = cls;
  return el;
}
function notify(message) { text("notice",message); $("notice").hidden = !message; }
async function api(path, body) {
  const opts = {cache:"no-store", signal:AbortSignal.timeout(7000)};
  if (body) Object.assign(opts,{method:"POST",headers:{"Content-Type":"application/json","X-PiperX-Control":"1"},body:JSON.stringify(body)});
  const response = await fetch(path,opts);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}
function url(path, params) { return "/api/"+path+"?"+new URLSearchParams(params); }
function safe(fn) { return async (...args) => {try {await fn(...args);} catch(e){notify(e.message);}};}
function options(select, items, value) {
  const key = JSON.stringify(items);
  if (select.dataset.options !== key) {
    select.replaceChildren(...items.map(([v,t]) => new Option(t,v)));
    select.dataset.options = key;
  }
  select.value = String(value);
}
function badge(id, label, good, reason="") {
  text(id,label); $(id).className = good == null ? "" : good ? "ok" : "warn"; $(id).title = reason;
}

function makeCamera(role, name) {
  const box=node("article",null,"camera"), header=node("div",null,"camhead"), title=node("h3",name);
  title.append(node("small",role));
  const phase=node("span",null,"camphase"), stage=node("div",null,"stage");
  const img=node("img"), canvas=node("canvas"), hint=node("span","等待画面","placeholder");
  img.alt=name; img.hidden=true; canvas.width=640; canvas.height=480;
  const foot=node("div",null,"camfoot"), stamp=node("span"), age=node("span"), choice=node("select");
  choice.setAttribute("aria-label",name+"输入图片");
  choice.onchange=()=>{chosenFiles[role]=Number(choice.value); drawInput();};
  header.append(title,phase); stage.append(img,canvas,hint); foot.append(stamp,age);
  box.append(header,stage,foot,choice); $("views").append(box);
  cameras[role]={phase,img,canvas,hint,stamp,age,choice,stage};
  img.onload=()=>{hint.hidden=true; if(view==="input") drawMarks();};
  img.onerror=()=>{img.hidden=true; hint.hidden=false; hint.textContent="原始图像无法读取";};
}
makeCamera(roles[0],"固定相机"); makeCamera(roles[1],"腕部相机");
function imageSource(cam, src, hint) {
  cam.img.hidden=!src; cam.hint.hidden=!!src;
  if (src && cam.img.getAttribute("src")!==src) cam.img.src=src;
  if (!src) {cam.img.removeAttribute("src"); cam.hint.textContent=hint;}
}
function liveStatus() {
  const lag = (performance.now()-frameAt)/1000;
  const count=roles.filter(role=>live?.views[role] && live.views[role].age+lag<1 && live.channels?.[role]?.phase==="ready").length;
  const reasons=roles.map(r=>live?.channels?.[r]?.reason).filter(Boolean).join(" · ");
  badge("cameras","相机 · "+count+"/2 在线",count===2,reasons);
  if(view!=="live") return;
  for(const role of roles){
    const cam=cameras[role], frame=live?.views[role];
    const warming=live?.channels?.[role]?.phase==="warming";
    const age=frame ? frame.age+lag : null;
    cam.choice.hidden=true; cam.canvas.hidden=true;
    cam.phase.textContent=age!=null && age<1 ? (warming?"预热中":"实时") : "断流 / 过期";
    if(frame){
      if(cam.img.dataset.stamp!==String(frame.stamp)){
        imageSource(cam,"data:image/jpeg;base64,"+frame.jpg,"");
        cam.img.dataset.stamp=String(frame.stamp);
      }
      cam.stamp.textContent=new Date(frame.unix*1000).toLocaleTimeString("zh-CN",{hour12:false,fractionalSecondDigits:3,hour:"2-digit",minute:"2-digit",second:"2-digit"});
      cam.age.textContent="帧龄 "+Math.round(age*1000)+" ms";
    }else{
      delete cam.img.dataset.stamp;
      imageSource(cam,null,live?.channels?.[role]?.reason || (warming?"相机预热中":"等待相机连接"));
      cam.stamp.textContent="采集时间 —"; cam.age.textContent="帧龄 —";
    }
  }
}
async function liveLoop(){
  const start=performance.now();
  try {live=await api("/api/live"); frameAt=start; liveStatus();} catch{liveStatus();}
  setTimeout(liveLoop, Math.max(10,125-(performance.now()-start)));
}

function setView(mode){
  view=mode;
  $("liveTab").setAttribute("aria-pressed",mode==="live");
  $("inputTab").setAttribute("aria-pressed",mode==="input");
  $("inputControls").hidden=mode==="live";
  for(const cam of Object.values(cameras)) delete cam.img.dataset.stamp;
  if(mode==="live")liveStatus(); else drawInput();
}
function drawInput(){
  if(view!=="input")return;
  const images=record?.images || [];
  const groupId=item=>String(item.observation ?? "unknown");
  const groups=[...new Set(images.map(groupId))];
  if(!groups.includes(currentObs))currentObs=groups.at(-1) || "";
  options($("observation"),groups.map(v=>[v,v==="unknown"?"未记录编号":"#"+v]),currentObs);
  for(const role of roles){
    const cam=cameras[role];
    const files=images.filter(item=>groupId(item)===currentObs && item.camera===role);
    const file=files.find(i=>i.index===chosenFiles[role]) || files.at(-1);
    const original=$("original").checked && currentObs && currentObs!=="unknown";
    cam.choice.hidden=original || files.length<=1;
    options(cam.choice, files.map(f=>[f.index,"输入 "+(f.index+1)+" · "+f.label]),file?.index);
    let src=null;
    if(original) src=url("original",{run,obs:currentObs,camera:role});
    else if(file) src=url("input",{run,turn:record.selected,index:file.index});
    imageSource(cam,src,images.length ? "此观测未提交该视角" : "本轮暂无输入图片");
    cam.phase.textContent=original?"观测原图":"模型输入";
    cam.stamp.textContent=record && currentObs ? "第 "+record.selected+" 轮 · 观测 "+currentObs : "—";
    cam.age.textContent=file && !original ? file.label : "";
  }
  drawMarks();
}
function drawMarks(){
  const cam=cameras.over_shoulder;
  const show=view==="input" && $("marks").checked && $("original").checked && currentObs!=="unknown" && !!currentObs;
  cam.canvas.hidden=!show; cameras.wrist.canvas.hidden=true;
  if(!show)return;
  const w=cam.stage.clientWidth,h=cam.stage.clientHeight,scale=Math.min(w/640,h/480);
  cam.canvas.width=w; cam.canvas.height=h;
  const ctx=cam.canvas.getContext("2d");
  for(const e of record?.events || []){
    if(!Array.isArray(e.pixel) || String(e.observation)!==currentObs)continue;
    const x=(w-640*scale)/2+e.pixel[0]*scale,y=(h-480*scale)/2+e.pixel[1]*scale;
    ctx.strokeStyle=e.kind==="trajectory_preflight"?"#ffaf52":"#c3ff63";ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);ctx.stroke();
    const xyz=e.xyz_m || e.target_xyz || [];
    const label=(e.kind==="trajectory_preflight"?"目标 ":"选点 ")+e.pixel.map(Math.round).join(",")+" · "+xyz.map(n=>n.toFixed(3)).join(",")+" m";
    ctx.font="11px monospace";
    const labelWidth=ctx.measureText(label).width+6;
    const left=Math.max(0,Math.min(w-labelWidth,x+6)),top=Math.max(12,y-5);
    ctx.fillStyle="#17291edf";ctx.fillRect(left,top-12,labelWidth,15);
    ctx.fillStyle="#fbfff5";ctx.fillText(label,left+3,top);
  }
}

function entry(parent,label,body,cls=""){
  const el=node("div",null,"entry "+cls);el.append(node("label",label),node("pre",body));parent.append(el);
}
// Older runs have the closing goal only on the preceding robot_call event.
function fullCloseRequested(e){
  return e.name==="gripper" && /^\(\s*(?:['"]close['"]|0(?:\.0*)?)\s*,?\s*\)$/.test(e.args);
}
function closedWithoutContact(e,closing){
  return e.kind==="gripper_complete" && e.holding===false && Number.isFinite(e.width_m)
    && (e.goal_width_m===0 || (e.goal_width_m==null && closing));
}
function firstCloseWithoutContact(lines){
  let turn=0, closing=false;
  for(const line of lines.split("\n")){
    if(!line.trim())continue;
    let e;
    try{e=JSON.parse(line);}catch{continue;}
    if(e.kind==="model_turn")turn=e.turn;
    if(e.kind==="robot_call")closing=fullCloseRequested(e);
    if(closedWithoutContact(e,closing)){
      return {turn,width:e.width_m};
    }
  }
  return null;
}
let contactKey="", contactFinding=null;
async function showContactFinding(r, target){
  const key=r.id+"|"+r.actions+"|"+r.status;
  if(contactKey!==key){
    try{
      const resp=await fetch(url("raw",{run:r.id,kind:"events"}),{signal:AbortSignal.timeout(6000)});
      if(!resp.ok || !target.isConnected)return;
      const evidence=firstCloseWithoutContact(await resp.text());
      if(!target.isConnected)return;
      contactKey=key; contactFinding=evidence;
    }catch{return;}
  }
  if(!contactFinding || !target.isConnected)return;
  const {turn,width}=contactFinding;
  const link=node("button","第 "+turn+" 轮首次闭合未检测到夹持 · "+(width*1000).toFixed(1)+" mm");
  link.onclick=safe(async()=>{pinnedTurn=turn; await refreshRecord(); setView("input");});
  target.replaceChildren(link);
}
function eventEntry(parent,e,closing){
  switch(e.kind){
    case "robot_call":
      return entry(parent,["goto","gripper","home","arc"].includes(e.name)?"模型请求动作":"工具调用",e.name+" "+e.args+" "+e.kwargs);
    case "robot_result": return entry(parent,"工具返回 · "+e.name,e.result);
    case "trajectory_preflight":return entry(parent,"轨迹预检通过",JSON.stringify(e.target_xyz)+" m · "+e.duration_s.toFixed(2)+" s");
    case "motion_begin":case "motion_start":return entry(parent,"机械臂开始执行",JSON.stringify(e.target || e.target_xyz));
    case "motion_complete":return entry(parent,"机械臂执行完成","位置误差 "+(1000*e.position_error_m).toFixed(2)+" mm","done");
    case "gripper_complete":
      if(closedWithoutContact(e,closing))return entry(parent,"闭合完成 · 未检测到夹持","实测开度 "+(e.width_m*1000).toFixed(1)+" mm","rejected");
      return entry(parent,"夹爪执行完成","开度 "+(e.width_m*1000).toFixed(1)+" mm · "+(e.holding?"检测到夹持":"未检测到夹持"),"done");
    case "depth_point":return entry(parent,"像素与坐标 · 观测 "+e.observation,e.pixel.join(", ")+" px → "+e.xyz_m.map(n=>n.toFixed(4)).join(", ")+" m");
    case "robot_call_timing":if(e.error)return entry(parent,"工具拒绝或失败 · "+e.name,e.error,"rejected");break;
    case "cell_result":return entry(parent,e.stopped?"会话停止":"工具代码输出",e.output,e.stopped?"rejected":"");
    case "grasp_height_rejected":return entry(parent,"抓取高度未通过",e.reason,"rejected");
    case "block_grasp_target":return entry(parent,"蓝块抓取目标","指尖目标高度 "+(e.target_xyz[2]*1000).toFixed(1)+" mm · 低于顶面 "+((e.top_z_m-e.target_xyz[2])*1000).toFixed(1)+" mm · 夹爪偏航 "+e.yaw_deg.toFixed(1)+"°");
    case "block_grasp_rejected":return entry(parent,"蓝块夹持位置未对准",e.reason,"rejected");
    case "block_depth_stop":return entry(parent,"蓝块深度复测未通过",e.reason,"rejected");
    case "block_depth_recovered":return entry(parent,"蓝块深度复测通过","观测 "+e.observations.join("、")+" · 已获得抓取位姿");
    case "close_without_contact":return entry(parent,"闭合未检测到夹持",e.reason,"rejected");
    case "motion_error":case "motion_fault":case "session_error":case "operator_stop":return entry(parent,"运行中止",e.error || e.reason || JSON.stringify(e),"rejected");
  }
}
function renderRecord(){
  const r=record;
  $("idle").hidden=true;$("record").hidden=false;
  const status=statuses[r.status] || r.status;
  text("recordStatus",status);
  const timing=r.events.find(e=>e.kind==="model_turn");
  $("runInfo").replaceChildren(node("h3",r.task || modes[r.mode]),node("div","runs/"+r.id,"runpath"),
    node("div",[modes[r.mode] || r.mode,"第 "+r.selected+" / "+r.turns.length+" 轮",timing?timing.seconds.toFixed(2)+" s":"耗时 —","已完成 "+r.actions+" 次动作"].join("　·　"),"metric"));
  if(r.mode==="execute" && r.actions){
    const contact=node("div");$("runInfo").append(contact);
    showContactFinding(r,contact);
  }
  options($("turn"),[["0","最新轮"],...r.turns.map(t=>[t,"第 "+t+" 轮"])],pinnedTurn);
  const timeline=$("timeline"),fragment=document.createDocumentFragment(),message=r.reply?.choices?.[0]?.message;
  if(message?.content)entry(fragment,"H200 回复",message.content);
  for(const call of message?.tool_calls || []){
    const fn=call.function;let value=fn.arguments;
    try{const obj=JSON.parse(value);value=obj.code || JSON.stringify(obj,null,2);}catch{}
    entry(fragment,"H200 工具请求 · "+fn.name,value,"code");
  }
  if(!r.reply && r.selected)entry(fragment,"等待模型回复","H200 返回完整回复后更新本轮。");
  let closing=false;
  for(const e of r.events){
    if(e.kind==="robot_call")closing=fullCloseRequested(e);
    eventEntry(fragment,e,closing);
  }
  const reason=r.result.reason || r.result.motion_failure || r.result.error || r.session.error;
  if(r.result.status)entry(fragment,"运行结果 · "+status,[reason,r.session.stop_reason].filter(Boolean).join("\n") || (r.result.finish ? JSON.stringify(r.result.finish) : status));
  const pos=timeline.scrollTop;timeline.replaceChildren(fragment);
  timeline.scrollTop=$("follow").checked?timeline.scrollHeight:pos;
  text("console",r.console || "该实验没有网页终端记录。");
  $("review").hidden=!!active && r.id===active.id || r.status==="running";
  if(lastReview!==r.id){
    $("verdict").value=r.review.verdict || "unrated";$("notes").value=r.review.notes || "";
    text("saved","");lastReview=r.id;
  }
  if(view==="input")drawInput();
  if($("raw").open)loadRaw();
}
async function refreshRecord(){
  if(!run)return;
  const version=++selectedVersion;
  const data=await api(url("record",{run,turn:pinnedTurn}));
  if(version!==selectedVersion)return;
  const key=JSON.stringify(data);
  if(key!==lastDetail){
    const changed=data.id!==record?.id || data.selected!==record?.selected;
    record=data;lastDetail=key;
    if(changed){currentObs="";chosenFiles={};}
    renderRecord();
  }
}
async function selectRun(id,mode){
  run=id;pinnedTurn=0;lastDetail="";lastRaw="";currentObs="";chosenFiles={};record=null;
  $("archive").close();controls();setView(mode);
  await refreshRecord();
}
async function loadRaw(){
  if(!record || !$("raw").open)return;
  const kind=$("rawKind").value, endpoint=url("raw",{run,turn:record.selected,kind});
  const key=endpoint+(record.status==="running"?record.events.length+String(!!record.reply):record.status);
  if(lastRaw===key)return;
  lastRaw=key;
  const version=++rawVersion;
  try{
    const resp=await fetch(endpoint,{signal:AbortSignal.timeout(8000)});
    const body=resp.ok?await resp.text():"该文件尚未生成";
    if(version===rawVersion)text("rawBody",body);
  }catch{if(version===rawVersion){text("rawBody","读取失败");lastRaw="";}}
}
function rows(target,items){
  target.replaceChildren(...items.map(item=>{
    const button=node("button",null,"runrow");
    button.append(node("strong",item.task || modes[item.mode]),node("span",item.id+" · "+(statuses[item.status] || item.status)));
    button.onclick=safe(()=>selectRun(item.id,"input"));return button;
  }));
  if(!items.length)target.append(node("p","尚无实验记录"));
}
async function archive(){
  const runs=await api("/api/runs");rows($("recent"),runs.slice(0,3));rows($("archiveList"),runs);
}
function controls(){
  for(const id of ["preview","execute","home"])$(id).disabled=pending || !!active;
  $("stop").disabled=!active?.id || !!active.stopping;
  $("current").hidden=!active?.id || active.id===run;
  $("stop").title=active?.id || "停止当前网页会话";
  text("mode",active?(active.stopping?"正在停止":modes[active.mode] || "运行中"):"空闲");
}
async function refreshState(){
  try{
    const s=await api("/api/state"), was=active;
    active=s.active;controls();
    badge("h200","H200 · "+(s.h200.ready==null?"检测中":s.h200.ready?"就绪":"未就绪"),s.h200.ready,s.h200.reason);
    badge("robot","机器人 · "+(s.robot.fresh?"反馈在线":"反馈离线"),s.robot.fresh,s.robot.fresh?"夹爪开度 "+s.robot.width_mm+" mm":s.robot.reason);
    if(active?.id && !was?.id && (!run || sessionStorage.getItem("piperx-run")===active.id)) await selectRun(active.id,"live");
    if(run && (active?.id===run || was?.id===run)) await refreshRecord();
    if(was && !active) {sessionStorage.removeItem("piperx-run");await archive();}
  }catch(e){
    badge("h200","控制台 · 连接中断",false,e.message);badge("robot","机器人 · 状态未知",null);
    for(const id of ["preview","execute","home"])$(id).disabled=true;
  }
  setTimeout(refreshState,800);
}
async function heartbeat(){
  const id=sessionStorage.getItem("piperx-run");
  if(id)try{await api("/api/heartbeat",{id,owner});}catch{}
  setTimeout(heartbeat,1800);
}
async function start(mode,confirmed=false){
  if(pending || active)return;
  const task=mode==="home"?"返回六轴零位":$("task").value;
  if(!task.trim())throw Error("请填写任务指令");
  pending=true;controls();notify("");
  try{
    const result=await api("/api/start",{mode,task,confirmed,owner});
    sessionStorage.setItem("piperx-run",result.id);active={id:result.id,mode};
    await selectRun(result.id,"live");
  }finally{pending=false;controls();}
}
let requestedMode="";
function confirmStart(mode){
  requestedMode=mode;$("onsite").checked=false;
  text("confirmTitle",mode==="home"?"返回六轴零位":"启动实机执行");
  text("confirmText",mode==="home"?"程序将检查回位轨迹，预检通过后控制机械臂回零。":"将重新采图并向 H200 请求动作，可能驱动机械臂与夹爪。");
  text("onsiteLabel",mode==="home"?"已在现场确认夹爪为空、回位路径畅通":"已在现场确认工作区畅通，能够操作硬件急停");
  $("confirm").returnValue="";$("confirm").showModal();
}
$("confirm").onclose=safe(()=>{if($("confirm").returnValue==="go")return start(requestedMode,true);});
for(const button of document.querySelectorAll(".close"))button.onclick=()=>button.closest("dialog").close("");
$("preview").onclick=safe(()=>start("preview"));$("execute").onclick=()=>confirmStart("execute");$("home").onclick=()=>confirmStart("home");
$("stop").onclick=safe(async()=>{const id=active?.id;if(!id)return;await api("/api/stop",{id});notify("已请求软件停止，等待本地进程退出。");});
$("current").onclick=safe(()=>selectRun(active.id,"live"));
$("history").onclick=safe(async()=>{await archive();$("archive").showModal();});
$("liveTab").onclick=()=>setView("live");$("inputTab").onclick=()=>setView("input");
$("observation").onchange=()=>{currentObs=$("observation").value;chosenFiles={};drawInput();};
$("original").onchange=()=>{if(!$("original").checked)$("marks").checked=false;drawInput();};
$("marks").onchange=()=>{if($("marks").checked)$("original").checked=true;drawInput();};
$("turn").onchange=safe(async()=>{pinnedTurn=Number($("turn").value);await refreshRecord();setView("input");});
$("copy").onclick=safe(async()=>{await navigator.clipboard.writeText($("timeline").innerText);notify("已复制本轮输出。");});
$("follow").onchange=()=>{if($("follow").checked)$("timeline").scrollTop=$("timeline").scrollHeight;};
$("raw").ontoggle=loadRaw;$("rawKind").onchange=loadRaw;
$("review").onsubmit=safe(async e=>{e.preventDefault();const id=run;await api("/api/review",{id,verdict:$("verdict").value,notes:$("notes").value});if(id===run)text("saved","已保存");});
window.addEventListener("resize",drawMarks);
safe(archive)();setView("live");liveLoop();setInterval(liveStatus,300);refreshState();heartbeat();
