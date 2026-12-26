<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>One thought</title>
    <script type="importmap">{ "imports": { "three": "./lib/three.module.js" } }</script>
    <script src="./lib/gsap.min.js"></script>
    <style>
      @font-face { font-family: "Barlow"; font-weight: 500; src: url("assets/fonts/barlow-500.woff2") format("woff2"); }
      @font-face { font-family: "Barlow"; font-weight: 600; src: url("assets/fonts/barlow-600.woff2") format("woff2"); }
      @font-face { font-family: "Barlow"; font-weight: 700; src: url("assets/fonts/barlow-700.woff2") format("woff2"); }
      html, body { margin: 0; background: #14110d; }
      #root { position: relative; width: 1920px; height: 1080px; overflow: hidden; background: #14110d; font-family: "Barlow", sans-serif; }
      #ground { position: absolute; inset: 0; background: #14110d; }
      .real { position: absolute; left: 0; top: 0; width: 1920px; height: 1080px; object-fit: cover; filter: brightness(0.94) contrast(1.05); }
      #mind, #tags { position: absolute; inset: 0; width: 1920px; height: 1080px; }
      .shade { position: absolute; inset: 0; }
      .left { background: radial-gradient(ellipse 1500px 760px at 0% 100%, rgba(20, 17, 13, 0.88), rgba(20, 17, 13, 0.66) 42%, rgba(20, 17, 13, 0.22) 76%, rgba(20, 17, 13, 0)); }
      .right { background: radial-gradient(ellipse 900px 560px at 100% 100%, rgba(20, 17, 13, 0.86), rgba(20, 17, 13, 0.6) 46%, rgba(20, 17, 13, 0.18) 78%, rgba(20, 17, 13, 0)); }
      .left.wide { background: radial-gradient(ellipse 2050px 860px at 0% 100%, rgba(20, 17, 13, 0.92), rgba(20, 17, 13, 0.76) 46%, rgba(20, 17, 13, 0.3) 78%, rgba(20, 17, 13, 0)); }
      .low { background: linear-gradient(to top, rgba(20, 17, 13, 0.94), rgba(20, 17, 13, 0.88) 34%, rgba(20, 17, 13, 0) 60%); }
      .foot { background: linear-gradient(to top, rgba(20, 17, 13, 0.92), rgba(20, 17, 13, 0.8) 21%, rgba(20, 17, 13, 0) 36%); }
      #dive { position: absolute; left: 0; top: 0; width: 1920px; height: 1080px; transform-origin: 0 0; }
      .race { position: absolute; left: @GX@px; top: @GY@px; width: @GW@px; height: @GH@px; filter: brightness(0.94) contrast(1.05); }
      .half { position: absolute; top: 0; width: 960px; height: 1080px; }
      .rule { left: 0; }
      .opus { left: 960px; }
      video.half { filter: brightness(0.94) contrast(1.05); }
      h2.half { box-sizing: border-box; height: 220px; margin: 0; padding: 54px 0 0 112px; background: linear-gradient(rgba(20, 17, 13, 0.92), rgba(20, 17, 13, 0.8) 56%, rgba(20, 17, 13, 0)); color: #fbf5ea; font-size: 64px; font-weight: 600; line-height: 1; }
      h2.half.opus { padding-left: 64px; color: #ff8a1f; }
      .line.half { left: 1024px; top: auto; width: auto; height: auto; }
      .side { position: absolute; left: 112px; color: #fbf5ea; font-size: 44px; font-weight: 600; line-height: 1; }
      .side h2 { margin: 6px 0 26px; font-size: 46px; font-weight: 600; white-space: nowrap; }
      .side p { margin: 0 0 14px; }
      .side b { font-weight: 700; font-variant-numeric: tabular-nums; }
      .side .out { font-size: 64px; }
      .side .out b { font-size: 132px; letter-spacing: -0.02em; line-height: 0.86; }
      .side .fell { font-size: 64px; color: #ff5a6c; }
      .pick { color: #ff8a1f; }
      .fall { color: #ff5a6c; }
      .wall { position: absolute; margin: 0; width: @TW@px; height: 50px; line-height: 52px; background: linear-gradient(rgba(20, 17, 13, 0), rgba(20, 17, 13, 0.75)); text-align: center; color: #fbf5ea; font-size: 34px; font-weight: 600; font-variant-numeric: tabular-nums; }
      .ladder { position: absolute; left: 112px; bottom: 108px; display: grid; grid-template-columns: repeat(7, auto); column-gap: 14px; row-gap: 10px; align-items: baseline; color: #fbf5ea; font-size: 60px; font-weight: 600; line-height: 1; white-space: nowrap; }
      .ladder b { font-weight: 700; text-align: right; padding-left: 34px; font-variant-numeric: tabular-nums; }
      .line { position: absolute; left: 112px; bottom: 100px; margin: 0; color: #fbf5ea; font-weight: 600; font-size: 84px; line-height: 0.98; letter-spacing: -0.012em; white-space: nowrap; }
      .line .w { display: inline-block; white-space: pre; }
      .line .pick { color: #ff8a1f; }
      .line .fall { color: #ff5a6c; }
      .line.big { font-size: 122px; }
      .line.ink { color: #1c1712; }  
      .line.ink.big { font-size: 118px; }
      .line.ink .fall { color: #cf1236; }
      .line.ink .pick { color: #b84a00; }
      .line.top { bottom: auto; top: 54px; }
      .line.over { bottom: 338px; }
      .line.small { bottom: 44px; font-size: 41px; font-weight: 500; letter-spacing: 0; color: #d9cfbd; }
      .tally { position: absolute; right: 112px; bottom: 100px; margin: 0; display: grid; grid-template-columns: auto auto; column-gap: 22px; row-gap: 2px; color: #fbf5ea; font-size: 46px; font-weight: 600; line-height: 1.02; }
      .tally b { font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; }
    </style>
  </head>
  <body data-stand="@STAND@">
    <div id="root" data-composition-id="main" data-start="0" data-duration="@DUR@" data-width="1920" data-height="1080">
      <div id="ground"></div>
@CLIPS@
      <canvas id="mind" width="1920" height="1080" data-layout-ignore></canvas>
@SHADES@
      <canvas id="tags" width="1920" height="1080" data-layout-ignore></canvas>
@LINES@
    </div>
    <script>
      window.__timelines = window.__timelines || {};
      const tl = gsap.timeline({ paused: true });
      for (const el of document.querySelectorAll(".line")) {
        const a = +el.dataset.start, d = +el.dataset.duration, w = el.querySelectorAll(".w");
        tl.fromTo(w, { opacity: 0, filter: "blur(7px)" }, { opacity: 1, filter: "blur(0px)", duration: 0.14, stagger: 0.055, ease: "power2.out" }, a);
        if (!el.dataset.cut) tl.to(w, { opacity: 0, filter: "blur(8px)", duration: 0.16, ease: "power2.in" }, a + d - 0.18);
      }
      for (const el of document.querySelectorAll(".shade")) if (+el.dataset.start > 0 && !el.dataset.cut) tl.fromTo(el, { opacity: 0 }, { opacity: 1, duration: 0.5, ease: "power1.inOut" }, +el.dataset.start);
      const at = @AT@, s = @TH@ / 1080, side = (1920 - @TW@ / s) / 2;  // the tile is the middle of the full frame
      if (document.getElementById("dive")) tl.fromTo("#dive", { x: @GX@ - side * s, y: @DY@, scale: s, clipPath: `inset(0px ${side}px 0px ${side}px)` },
        { x: 0, y: 0, scale: 1, clipPath: "inset(0px 0px 0px 0px)", duration: at.in - at.dive, ease: "power2.inOut" }, at.dive);
      tl.set("#tally", { opacity: 0 }, at.tube);
      tl.set("#tally", { opacity: 1 }, at.turn39);
      tl.to(".side, .wall", { opacity: 0, duration: 0.25 }, at.dive);
      const cells = document.querySelectorAll(".ladder .cell"), t0 = +document.getElementById("ladder").dataset.start;
      cells.forEach((c, k) => tl.fromTo(c, { opacity: 0, filter: "blur(7px)" }, { opacity: 1, filter: "blur(0px)", duration: 0.16, ease: "power2.out" }, t0 + Math.floor(k / 7) * 0.75 + (k % 7) * 0.04));
      window.__timelines["main"] = tl;
    </script>
    <script type="module" src="./film.js"></script>
  </body>
</html>
