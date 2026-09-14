"""通用回放底部工具栏；不读取仿真状态或改变播放逻辑。"""

LAYOUT = '''<style id="fixed-toolbar-style">
    body { padding-bottom:var(--toolbar-clearance,180px); }
    .toolbar { position:fixed; bottom:0; left:50%; transform:translateX(-50%);
      width:calc(100% - 24px); max-width:1444px; z-index:1000; margin:0;
      border-radius:12px 12px 0 0; background:#111b2e;
      box-shadow:0 -6px 24px rgba(0,0,0,.35);
      padding-bottom:calc(10px + env(safe-area-inset-bottom,0px));
      max-height:50vh; overflow-y:auto; }
    .toolbar #timeline { flex:1 1 240px; max-width:100%; }
    @media(max-width:520px) { .toolbar { width:100%; gap:6px; padding-left:8px; padding-right:8px; }
      .toolbar #timeline { flex-basis:100%; min-width:0; } }
    </style>
    <script id="fixed-toolbar-layout">
    document.addEventListener('DOMContentLoaded',()=>{
      const bar=document.querySelector('.toolbar');
      function reserveToolbarSpace(){
        document.documentElement.style.setProperty('--toolbar-clearance',Math.ceil(bar.getBoundingClientRect().height+16)+'px');
      }
      reserveToolbarSpace();
      if(typeof ResizeObserver!=='undefined')new ResizeObserver(reserveToolbarSpace).observe(bar);
      window.addEventListener('resize',reserveToolbarSpace);
    });
    </script>
'''


def apply_layout(html):
    if 'id="fixed-toolbar-layout"' in html:
        return html
    if html.count('</head>') != 1:
        raise ValueError('head anchor count != 1')
    return html.replace('</head>', LAYOUT + '</head>', 1)
