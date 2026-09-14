"""Reversible display-only transformations for the experimental replay."""
import base64
import re

OLD_HINT = '拖动旋转、Ctrl+滚轮缩放；普通滚轮滚页面，暂停后可操作相机，继续播放不会重置相机。'
NEW_HINT = '3D：拖动旋转、滚轮缩放；X-Y：滚轮缩放、拖动平移、双击复位。播放不会自动改变视角；图外滚轮滚动页面。'

def normalize_mini_display(html):
    html = html.replace('<h2>可拖动 3D 主视图</h2>', '<h2>可拖动 3D 主视图（上排通栏）</h2>')
    html = html.replace(NEW_HINT, OLD_HINT).replace('拖动旋转、滚轮缩放；普通滚轮滚页面，暂停后可操作相机，继续播放不会重置相机。', OLD_HINT)
    return re.sub(r'/\*mini-original:([A-Za-z0-9+/=]+)\*/[\s\S]*?/\*mini-end\*/',
                  lambda m: base64.b64decode(m[1]).decode('utf-8'), html)


def refine_mini_display(html):
    def replace(pattern, transform):
        nonlocal html
        def apply(match):
            original = match[0]
            encoded = base64.b64encode(original.encode('utf-8')).decode('ascii')
            return '/*mini-original:' + encoded + '*/' + transform(original) + '/*mini-end*/'
        html, count = re.subn(pattern, apply, html, count=1)
        if count != 1:
            raise ValueError('Missing mini display source: ' + pattern)

    projection = r'''function xyViewBounds() {
      return {x:mapBounds[0].slice(),y:mapBounds[1].slice()};
    }
    function xyPlotGeometry(width,height) { const base=xyViewBounds(),pad=30,w=Math.max(width-2*pad,1),h=Math.max(height-2*pad,1),camera=xyViewBounds.camera||(xyViewBounds.camera={zoom:1,dx:0,dy:0}),scale=Math.min(w/(base.x[1]-base.x[0]),h/(base.y[1]-base.y[0]))*camera.zoom,cx=(base.x[0]+base.x[1])/2+camera.dx,cy=(base.y[0]+base.y[1])/2+camera.dy,bounds={x:[cx-w/(2*scale),cx+w/(2*scale)],y:[cy-h/(2*scale),cy+h/(2*scale)]};return {left:pad,right:pad+w,top:pad,bottom:pad+h,width:w,height:h,scale,bounds}; }
    function xyProject(point,width,height) { const p=xyPlotGeometry(width,height);return {x:p.left+(point[0]-p.bounds.x[0])*p.scale,y:p.bottom-(point[1]-p.bounds.y[0])*p.scale}; }
    function xzPlotGeometry(width,height) {const left=36,top=28,w=Math.max(width-48,1),h=Math.max(height-54,1);return {left,right:left+w,top,bottom:top+h,width:w,height:h,scaleX:w/(mapBounds[0][1]-mapBounds[0][0]),scaleZ:h/(mapBounds[2][1]-mapBounds[2][0])};}
    function xzProject(point,width,height) {const p=xzPlotGeometry(width,height);return {x:p.left+(point[0]-mapBounds[0][0])*p.scaleX,y:p.bottom-((point.length>=3?point[2]:point[1])-mapBounds[2][0])*p.scaleZ};}
    '''
    replace(r'function xyPlotGeometry[\s\S]*?(?=function projector)', lambda _: projection)
    def function(name, transform):
        replace(r'function '+name+r'\([^\n]*', transform)

    # Fit against the initial orientation, never refit while dragging.
    function('mapFitScale3d', lambda s:s.replace('mapCorners3d().map(cameraCoordinates3d)', 'mapCorners3d().map(point=>{const c=worldCenter(),x=point[0]-c.x,y=point[1]-c.y,z=point[2]-c.z,cy=Math.cos(-.72),sy=Math.sin(-.72),x1=cy*x-sy*y,y1=sy*x+cy*y;return {x:x1,y:Math.cos(-.52)*y1-Math.sin(-.52)*z};})'))
    function('obstacleRangesXY', lambda s: s.replace('if(document.getElementById("toggle-labels")', 'if(false&&document.getElementById("toggle-labels")'))
    function('obstacleRangesXZ', lambda s: s.replace('ctx.fillRect(left.x,left.y,right.x-left.x,right.y-left.y);','').replace('rgba(colors.obstacle,.98)','rgba(colors.obstacle,.38)').replace('rgba(colors.hard,.88)','rgba(colors.hard,.25)').replace('rgba(colors.soft,.6)','rgba(colors.soft,.18)'))
    function('drawUnit', lambda s: s.replace('if(document.getElementById("toggle-labels")','if((mode==="3d"||selected)&&document.getElementById("toggle-labels")'))
    function('drawWaypointMarkers', lambda s: s.replace('ctx.arc(point.x,point.y,3,','ctx.arc(point.x,point.y,mode==="3d"?3:1.15,').replace('if(labels){','if(labels&&(mode==="3d"||selectedUnitId===unit.unit_id)){').replace('ctx.arc(point.x,point.y,mode==="3d"?3:1.15,0,Math.PI*2);ctx.stroke();','ctx.arc(point.x,point.y,mode==="3d"?3:1.15,0,Math.PI*2);if(mode==="3d")ctx.stroke();else{ctx.fillStyle=rgba(colors.route,.65);ctx.fill();}'))
    function('drawEstimates', lambda s: s.replace('ctx.fillText(`${estimate.target_id} 估计`,','if(mode==="3d")ctx.fillText(`${estimate.target_id} 估计`,'))
    arrow = r'''function drawAxisArrow(ctx,a,b,color) { const dx=b.x-a.x,dy=b.y-a.y,n=Math.hypot(dx,dy);if(n<1e-6)return;const ux=dx/n,uy=dy/n,size=10;line(ctx,[a,b],color,3);polygon(ctx,[b,{x:b.x-size*ux+size*.45*uy,y:b.y-size*uy-size*.45*ux},{x:b.x-size*ux-size*.45*uy,y:b.y-size*uy+size*.45*ux}],color); }
    '''
    function('drawAxes3d',lambda s:arrow+s.replace('line(ctx,[p(origin),p(x)],"#e67e22",1.4)', 'drawAxisArrow(ctx,p(origin),p(x),"#e67e22")').replace('line(ctx,[p(origin),p(y)],"#4ade80",1.4)', 'drawAxisArrow(ctx,p(origin),p(y),"#4ade80")').replace('line(ctx,[p(origin),p(z)],"#60a5fa",1.4)', 'drawAxisArrow(ctx,p(origin),p(z),"#60a5fa")'))
    axis = r'''function drawAxisFrame(ctx,width,height,mode) {
      const plot=mode==="xy"?xyPlotGeometry(width,height):xzPlotGeometry(width,height),project=p=>mode==="xy"?xyProject(p,width,height):xzProject(p,width,height),bounds=mode==="xy"?plot.bounds:{x:mapBounds[0],y:mapBounds[2]};
      ctx.save();ctx.font="10px Segoe UI,Microsoft YaHei,sans-serif";ctx.strokeStyle=rgba(colors.grid,.95);ctx.strokeRect(plot.left,plot.top,plot.width,plot.height);
      const stepX=500,stepY=mode==="xy"?500:100;
      for(let x=Math.ceil(bounds.x[0]/stepX)*stepX;x<=bounds.x[1];x+=stepX){const a=project([x,bounds.y[0]]),b=project([x,bounds.y[1]]);line(ctx,[a,b],rgba(colors.grid,.5),.8);ctx.fillStyle=colors.muted;ctx.fillText(String(x),a.x-10,plot.bottom+13);}
      for(let y=Math.ceil(bounds.y[0]/stepY)*stepY;y<=bounds.y[1];y+=stepY){const a=project([bounds.x[0],y]),b=project([bounds.x[1],y]);line(ctx,[a,b],rgba(colors.grid,.5),.8);ctx.fillStyle=colors.muted;ctx.fillText(String(y),Math.max(1,plot.left-33),a.y+3);}
      if(mode==="xz"){const a=project([bounds.x[0],0]),b=project([bounds.x[1],0]);line(ctx,[a,b],rgba("#8be9ff",.95),1.5,[6,4]);ctx.fillStyle=colors.muted;ctx.fillText("垂向放大 · 非等比例",plot.left,16);}
      ctx.fillStyle=colors.muted;ctx.fillText("x / m",width-48,height-4);ctx.fillText(mode==="xy"?"y / m":"z / m",4,16);ctx.restore();
      const origin={x:plot.left,y:plot.bottom};drawAxisArrow(ctx,origin,{x:plot.right,y:plot.bottom},"#e67e22");drawAxisArrow(ctx,origin,{x:plot.left,y:plot.top},mode==="xy"?"#4ade80":"#60a5fa");
    }'''
    function('drawAxisFrame', lambda _: axis)
    for name, mode in [('drawXY','xy'),('drawXZ','xz')]:
        def clipped(source, mode=mode):
            geometry='xyPlotGeometry' if mode=='xy' else 'xzPlotGeometry'
            anchor=f'drawAxisFrame(ctx,width,height,"{mode}");'
            source=source.replace(anchor,anchor+f'const plot={geometry}(width,height);ctx.save();clipPlot(ctx, plot);')
            source=source.rsplit('}',1)[0]+'ctx.restore(); }'
            if mode=='xy':source='function clipPlot(ctx, plot) {ctx.beginPath();ctx.rect(plot.left,plot.top,plot.width,plot.height);ctx.clip();}\n    '+source
            return source
        function(name,clipped)
    replace(r'scene3d.addEventListener\("wheel",event=>\{[^\n]*', lambda s:s.replace('if(!event.ctrlKey)return;', ''))
    interactions = r'''canvasXY.style.cursor="grab";canvasXY.style.touchAction="none";
    canvasXY.addEventListener("wheel",event=>{
      event.preventDefault();const rect=canvasXY.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top,old=xyPlotGeometry(rect.width,rect.height),camera=xyViewBounds.camera;
      const wx=old.bounds.x[0]+(x-old.left)/old.scale,wy=old.bounds.y[0]+(old.bottom-y)/old.scale;
      camera.zoom=clamp(camera.zoom*(event.deltaY>0?.9:1.1),.25,8);
      const next=xyPlotGeometry(rect.width,rect.height);camera.dx+=wx-(next.bounds.x[0]+(x-next.left)/next.scale);camera.dy+=wy-(next.bounds.y[0]+(next.bottom-y)/next.scale);drawAll();
    },{passive:false});
    let xyDrag=null;
    canvasXY.addEventListener("pointerdown",event=>{if(event.button!==0)return;event.preventDefault();xyDrag={x:event.clientX,y:event.clientY,id:event.pointerId};canvasXY.setPointerCapture(event.pointerId);canvasXY.style.cursor="grabbing";});
    canvasXY.addEventListener("pointermove",event=>{if(!xyDrag||xyDrag.id!==event.pointerId)return;const rect=canvasXY.getBoundingClientRect(),plot=xyPlotGeometry(rect.width,rect.height);xyViewBounds.camera.dx-=(event.clientX-xyDrag.x)/plot.scale;xyViewBounds.camera.dy+=(event.clientY-xyDrag.y)/plot.scale;xyDrag.x=event.clientX;xyDrag.y=event.clientY;drawAll();});
    const endXYDrag=()=>{xyDrag=null;canvasXY.style.cursor="grab";};
    canvasXY.addEventListener("pointerup",endXYDrag);canvasXY.addEventListener("pointercancel",endXYDrag);canvasXY.addEventListener("lostpointercapture",endXYDrag);
    canvasXY.addEventListener("dblclick",event=>{event.preventDefault();xyViewBounds.camera={zoom:1,dx:0,dy:0};drawAll();});
    document.getElementById("reset-xy-camera").addEventListener("click",()=>{endXYDrag();xyViewBounds.camera={zoom:1,dx:0,dy:0};drawAll();});
    '''
    replace(r'    window.addEventListener\("resize",render\);', lambda s:interactions+s)
    if 'id="reset-xy-camera"' not in html:
        html = html.replace('<h2>同步 X-Y 俯视图</h2><span class="small">共享 currentFrame</span>', '<h2>同步 X-Y 俯视图</h2><button id="reset-xy-camera" type="button" title="恢复完整地图范围">恢复视角</button>', 1)
    html=html.replace(OLD_HINT, NEW_HINT)
    reset_button = '<button id="reset-camera" type="button">恢复视角</button>'
    header = '<h2>可拖动 3D 主视图（上排通栏）</h2><span class="small">相机状态与仿真帧解耦</span>'
    if header in html:
        if html.count(reset_button) != 1:
            raise ValueError('Expected exactly one 3D reset button')
        html = html.replace(reset_button, '', 1).replace(header, '<h2>可拖动 3D 主视图</h2>' + reset_button, 1)
    else:
        html = html.replace('<h2>可拖动 3D 主视图（上排通栏）</h2>', '<h2>可拖动 3D 主视图</h2>')
    html = html.replace('真实比例显示圆柱贯穿高度、水面 z=0、路线和单位轨迹。', 'X-Z：垂向独立比例（非等比例）；柱体为淡色轮廓，实际高度以坐标读数为准。')
    return html
