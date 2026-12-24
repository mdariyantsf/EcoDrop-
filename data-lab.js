let pyodide = null;
let csvText = "";
let currentFileName = "";
let analysisResult = null;
let seriesChart = null;
let correlationChart = null;

const $ = id => document.getElementById(id);
function log(message) {
  const el = $("executionLog");
  el.textContent += "\n" + message;
  el.scrollTop = el.scrollHeight;
}
function setStatus(title, detail) {
  $("mainStatus").textContent = title;
  $("statusDetail").textContent = detail;
}
async function loadRuntime() {
  if (pyodide) return pyodide;
  $("loadRuntimeBtn").disabled = true;
  $("runtimeStatus").innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Loading Python…';
  setStatus("Loading browser Python", "Downloading the Python runtime and scientific packages. This may take a little while on the first visit.");
  log("Loading Pyodide runtime…");
  try {
    pyodide = await loadPyodide();
    await pyodide.loadPackage(["numpy", "pandas", "scikit-learn"]);
    const response = await fetch("python/analysis.py", {cache:"no-store"});
    if (!response.ok) throw new Error("Could not load python/analysis.py (HTTP " + response.status + "). Check that the python folder was uploaded.");
    const source = await response.text();
    pyodide.FS.writeFile("/analysis.py", source);
    await pyodide.runPythonAsync("import sys; sys.path.insert(0, '/')\nfrom analysis import inspect_dataset, evaluate_models");
    $("runtimeStatus").innerHTML = '<i class="fa-solid fa-circle-check"></i> Python ready';
    $("runtimeStatus").style.color = "#86efac";
    $("loadRuntimeBtn").innerHTML = '<i class="fa-brands fa-python"></i> Python runtime ready';
    log("Python, NumPy, Pandas and scikit-learn loaded successfully.");
    setStatus("Python runtime ready", "Upload a CSV file to begin a real analysis.");
    return pyodide;
  } catch (error) {
    $("runtimeStatus").innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> Runtime error';
    $("runtimeStatus").style.color = "#fca5a5";
    $("loadRuntimeBtn").disabled = false;
    setStatus("Python runtime could not load", error.message);
    log("ERROR: " + error.message);
    throw error;
  }
}
$("loadRuntimeBtn").addEventListener("click", () => loadRuntime().catch(()=>{}));

function parseCSVPreview(text) {
  const lines = text.replace(/^\uFEFF/,"").split(/\r?\n/).filter(x => x.trim()).slice(0,9);
  return lines.map(line => {
    const cells=[]; let cur="", quoted=false;
    for(let i=0;i<line.length;i++){
      const ch=line[i];
      if(ch === '"' && line[i+1] === '"' && quoted){cur+='"';i++;}
      else if(ch === '"') quoted=!quoted;
      else if(ch === "," && !quoted){cells.push(cur);cur="";}
      else cur+=ch;
    }
    cells.push(cur); return cells;
  });
}
function renderPreview(headers, rows) {
  const table=$("previewTable"); table.replaceChildren();
  const thead=document.createElement("thead"), hr=document.createElement("tr");
  headers.forEach(h=>{const th=document.createElement("th");th.textContent=h;hr.appendChild(th);});
  thead.appendChild(hr); table.appendChild(thead);
  const tbody=document.createElement("tbody");
  rows.forEach(row=>{const tr=document.createElement("tr");headers.forEach((_,i)=>{const td=document.createElement("td");td.textContent=row[i] ?? "";tr.appendChild(td);});tbody.appendChild(tr);});
  table.appendChild(tbody);
}
async function acceptFile(file) {
  if(!file) return;
  if(!file.name.toLowerCase().endsWith(".csv")) { setStatus("Unsupported file", "Please choose a CSV file."); return; }
  if(file.size > 20*1024*1024) { setStatus("File is too large", "For this browser workspace, choose a CSV smaller than 20 MB."); return; }
  csvText=await file.text(); currentFileName=file.name; analysisResult=null;
  $("fileMeta").textContent=`${file.name} · ${(file.size/1024).toFixed(1)} KB`;
  const rows=parseCSVPreview(csvText);
  if(rows.length<2){setStatus("CSV appears empty","The file needs a header row and at least one data row.");return;}
  renderPreview(rows[0],rows.slice(1));
  $("analyzeBtn").disabled=false;
  $("targetColumn").disabled=true; $("mlBtn").disabled=true;
  $("plotColumn").disabled=true;
  setStatus("Dataset loaded", "Load the Python runtime, then analyze the uploaded data.");
  log(`Selected ${file.name} (${file.size} bytes).`);
  if(!pyodide) await loadRuntime().catch(()=>{});
  if(pyodide) await analyzeDataset();
}
$("csvFile").addEventListener("change",e=>acceptFile(e.target.files[0]));
const dz=$("dropZone");
["dragenter","dragover"].forEach(type=>dz.addEventListener(type,e=>{e.preventDefault();dz.classList.add("drag");}));
["dragleave","drop"].forEach(type=>dz.addEventListener(type,e=>{e.preventDefault();dz.classList.remove("drag");}));
dz.addEventListener("drop",e=>acceptFile(e.dataTransfer.files[0]));

function pyCall(name,args) {
  pyodide.globals.set("_input_csv",csvText);
  if(args && args.target) pyodide.globals.set("_target_col",args.target);
  const result=pyodide.runPython(`${name}(_input_csv${args && args.target ? ", _target_col" : ""})`);
  try{return result.toJs({dict_converter:Object.fromEntries});}finally{result.destroy();}
}
function fmt(v) {return v===null || v===undefined || !Number.isFinite(Number(v)) ? "—" : Number(v).toLocaleString(undefined,{maximumFractionDigits:4});}
async function analyzeDataset() {
  if(!csvText) return;
  if(!pyodide) {await loadRuntime().catch(()=>{}); if(!pyodide)return;}
  $("analyzeBtn").disabled=true; setStatus("Analyzing dataset…","Python is calculating data quality, descriptive statistics and correlations.");
  try {
    analysisResult=pyCall("inspect_dataset");
    $("rowMetric").textContent=fmt(analysisResult.rows);
    $("colMetric").textContent=fmt(analysisResult.columns_count);
    $("missingMetric").textContent=fmt(analysisResult.missing);
    $("numericMetric").textContent=fmt(analysisResult.numeric_count);
    renderPreview(analysisResult.preview_headers,analysisResult.preview);
    renderStats(analysisResult.stats);
    populateSelectors(analysisResult.columns);
    renderCorrelation(analysisResult.correlation);
    setStatus("Analysis complete",`${currentFileName} · ${analysisResult.rows} rows inspected with Python.`);
    log(`Analysis complete: ${analysisResult.rows} rows, ${analysisResult.columns_count} columns, ${analysisResult.missing} missing cells.`);
  } catch(error) {setStatus("Analysis failed",error.message);log("ERROR: "+error.message);}
  finally {$("analyzeBtn").disabled=false;}
}
$("analyzeBtn").addEventListener("click",analyzeDataset);
function renderStats(stats) {
  const table=$("statsTable");table.replaceChildren();
  if(!stats.length){table.innerHTML='<tbody><tr><td class="empty-cell">No numeric columns were detected.</td></tr></tbody>';return;}
  const head=document.createElement("tr");
  ["Variable","Count","Mean","Std","Min","Median","Max"].forEach(x=>{const th=document.createElement("th");th.textContent=x;head.appendChild(th);});
  const thead=document.createElement("thead");thead.appendChild(head);table.appendChild(thead);
  const tbody=document.createElement("tbody");
  stats.forEach(s=>{const tr=document.createElement("tr");[s.name,fmt(s.count),fmt(s.mean),fmt(s.std),fmt(s.min),fmt(s.median),fmt(s.max)].forEach(x=>{const td=document.createElement("td");td.textContent=x;tr.appendChild(td);});tbody.appendChild(tr);});
  table.appendChild(tbody);
}
function populateSelectors(columns) {
  const numeric=columns.filter(c=>c.numeric);
  ["plotColumn","targetColumn"].forEach(id=>{
    const sel=$(id);sel.replaceChildren();
    numeric.forEach(c=>{const o=document.createElement("option");o.value=c.name;o.textContent=c.name;sel.appendChild(o);});
    sel.disabled=!numeric.length;
  });
  $("mlBtn").disabled=numeric.length<2;
  if(numeric.length){renderSeries(numeric[0].name);$("plotColumn").value=numeric[0].name;}
}
function renderCorrelation(c) {
  $("correlationEmpty").style.display=c.labels.length<2?"grid":"none";
  if(correlationChart)correlationChart.destroy();
  if(c.labels.length<2)return;
  correlationChart=new Chart($("correlationChart"),{type:"bar",data:{labels:c.labels,datasets:[{label:"Correlation with first numeric variable",data:c.matrix.map(row=>row[0]),backgroundColor:"#34d399aa",borderColor:"#34d399",borderWidth:1}]},options:{responsive:true,maintainAspectRatio:false,scales:{y:{min:-1,max:1,grid:{color:"#214633"},ticks:{color:"#9ab6a8"}},x:{grid:{display:false},ticks:{color:"#9ab6a8"}}},plugins:{legend:{display:false}}}});
}
function renderSeries(name) {
  if(!analysisResult || !pyodide)return;
  const numeric=analysisResult.columns.filter(c=>c.numeric).map(c=>c.name);
  const idx=numeric.indexOf(name);
  const stats=analysisResult.stats.find(s=>s.name===name);
  // Extract actual numeric values in Python, preserving row order.
  pyodide.globals.set("_input_csv",csvText);pyodide.globals.set("_plot_col",name);
  const arr=pyodide.runPython("import pandas as pd, io, numpy as np\n_df_plot=pd.read_csv(io.StringIO(_input_csv))\n[_v if pd.notna(_v) else None for _v in _df_plot[_plot_col].tolist()]");
  const vals=arr.toJs();arr.destroy();
  $("seriesEmpty").style.display="none";
  if(seriesChart)seriesChart.destroy();
  seriesChart=new Chart($("seriesChart"),{type:"line",data:{labels:vals.map((_,i)=>i+1),datasets:[{label:name,data:vals,borderColor:"#34d399",backgroundColor:"#34d39918",pointRadius:0,borderWidth:2,spanGaps:false,tension:.12,fill:true}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:"#c5e3d0"}}},scales:{x:{title:{display:true,text:"Row order",color:"#8eac9c"},ticks:{color:"#8eac9c",maxTicksLimit:10},grid:{color:"#173a28"}},y:{ticks:{color:"#8eac9c"},grid:{color:"#173a28"}}}}});
}
$("plotColumn").addEventListener("change",e=>renderSeries(e.target.value));
$("mlBtn").addEventListener("click",async()=>{
  if(!pyodide||!csvText)return;
  $("mlBtn").disabled=true;setStatus("Evaluating models…","Training Linear Regression and Random Forest on your selected target.");
  try{
    const result=pyCall("evaluate_models",{target:$("targetColumn").value});
    const wrap=$("mlResults");wrap.replaceChildren();
    const grid=document.createElement("div");grid.className="model-grid";
    result.results.forEach(r=>{
      const card=document.createElement("article");card.className="model-card";
      const h=document.createElement("h3");h.textContent=r.name;card.appendChild(h);
      [["MAE",r.mae],["RMSE",r.rmse],["R²",r.r2]].forEach(([label,value])=>{const p=document.createElement("p");p.innerHTML=`${label}: <strong>${fmt(value)}</strong>`;card.appendChild(p);});
      grid.appendChild(card);
    });
    wrap.appendChild(grid);
    const note=document.createElement("div");note.className="warning";note.textContent=`Target: ${result.target}. Features: ${result.features.join(", ")}. Train rows: ${result.train_rows}; test rows: ${result.test_rows}. ${result.note}`;
    wrap.appendChild(note);
    log(`ML evaluation completed for target "${result.target}".`);
    setStatus("Model evaluation complete","Metrics are calculated on held-out rows from your dataset.");
  }catch(error){$("mlResults").textContent=error.message;setStatus("Model evaluation failed",error.message);log("ML ERROR: "+error.message);}
  finally{$("mlBtn").disabled=false;}
});
