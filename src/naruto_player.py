#!/usr/bin/env python3
"""Player for revised hub.py; wire payload assumptions documented below."""
import argparse
import base64
import json
import time
import threading
import queue
from pathlib import Path
import cv2
import numpy as np
import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent
MEAN = np.array([.485,.456,.406], np.float32)
STD = np.array([.229,.224,.225], np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--player', choices=['p1','p2','cam1','cam2'], required=True)
    p.add_argument('--broker', default='10.10.16.119')
    p.add_argument('--port', type=int, default=1883)
    p.add_argument('--weights', type=Path, default=ROOT/'mobilenet_v3_small_224.onnx')
    p.add_argument('--classes', type=Path, default=ROOT/'classes.txt')
    p.add_argument('--engine', choices=['auto','ort','dnn'], default='auto')
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--fps', type=float, default=25)
    p.add_argument('--stream-width', type=int, default=400)
    p.add_argument('--stream-height', type=int, default=300)
    p.add_argument('--stream-quality', type=int, default=60)
    p.add_argument('--conf', type=float, default=.70)
    p.add_argument('--confirm-frames', type=int, default=5)
    p.add_argument('--box-scale', type=float, default=.55)
    p.add_argument('--quality', type=int, default=80)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--team', default='naruto')
    p.add_argument('--release-frames', type=int, default=5)
    p.add_argument('--ready-pin', type=int, default=17, help='BCM GPIO number')
    p.add_argument('--no-button', action='store_true')
    p.add_argument('--status-format', choices=['string','bool'], default='string')
    p.add_argument('--ready-format', choices=['json','plain'], default='json')
    a = p.parse_args()
    if (
        a.fps <= 0 or a.confirm_frames < 1 or not 0 <= a.conf <= 1
        or not 0 < a.box_scale <= 1 or not 1 <= a.quality <= 100
        or not 1 <= a.stream_quality <= 100 or a.stream_width < 1 or a.stream_height < 1
    ):
        p.error('Invalid FPS, confidence, confirm-frames, box-scale, stream size or quality')
    names = [s.strip() for s in a.classes.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not names: raise ValueError('Empty classes.txt')
    engine = a.engine
    if engine in ('auto','ort'):
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(str(a.weights), providers=['CPUExecutionProvider'])
            input_name = session.get_inputs()[0].name
            def infer(x): return session.run(None,{input_name:x})[0]
            engine = 'ort'
        except Exception as exc:
            if engine == 'ort': raise
            print('[ENGINE] ORT unavailable:', exc, flush=True)
            engine = 'dnn'
    if engine == 'dnn':
        net = cv2.dnn.readNetFromONNX(str(a.weights))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        def infer(x):
            net.setInput(x)
            return net.forward()
    print('[ENGINE]',engine,'classes:',names,flush=True)
    cap = cv2.VideoCapture(a.camera, cv2.CAP_V4L2)
    if not cap.isOpened(): raise RuntimeError('Cannot open USB camera')
    cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'YUYV'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.height)
    cap.set(cv2.CAP_PROP_FPS,30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,2)
    base = f'{a.team}/{a.player}'
    verify_topic = f'{a.team}/gw/verify'
    game_topic = f'{a.team}/gw/game'
    reset_tracker = threading.Event()
    last_round = None
    inbox = queue.Queue()
    connected = threading.Event()
    stop_event = threading.Event()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f'{a.team}-test-{a.player}')
    client.reconnect_delay_set(1, 5)
    client.max_queued_messages_set(32)
    _side = max(1, int(min(a.height, a.width) * a.box_scale))
    _rx = (a.width - _side) // 2
    _ry = max(0, min(a.height - _side, int(a.height * 0.52) - _side // 2))
    roi_box = [round(_rx / a.width, 3), round(_ry / a.height, 3), round((_rx + _side) / a.width, 3), round((_ry + _side) / a.height, 3)]
    def status(online, fps=0., ms=0., present=None):
        try: temp = round(int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000,1)
        except (OSError, ValueError): temp = 0.
        return json.dumps(dict(cam=a.player, online=online, state=('online' if online else 'offline') if a.status_format=='string' else online, ts=time.time(), fps=round(fps,1), infer_ms=round(ms,1), temp=temp, model=a.weights.name, conf=a.conf, watch=[n for n in names if n!='none'], present=[present] if present else [], zone=[0,0,1,1], roi=roi_box))
    client.will_set(base+'/status', status(False), qos=1, retain=True)
    def on_connect(c,u,f,reason,properties):
        if reason.is_failure:
            print('[MQTT] rejected:',reason,flush=True); return
        c.subscribe([(verify_topic,1),(game_topic,1),(base+'/cmd',1),(f'{a.team}/all/cmd',1)])
        c.publish(base+'/status',status(True),qos=1,retain=True)
        connected.set()
        print('[MQTT] connected:',a.broker,base,flush=True)
    def on_disconnect(c,u,flags,reason,properties):
        connected.clear()
        print('[MQTT] disconnected:',reason,flush=True)
    def on_message(c,u,msg):
        nonlocal last_round
        try:
            d=json.loads(msg.payload)
            if not isinstance(d,dict): return
            if msg.topic == game_topic:
                key = (d.get('game'), d.get('round'))
                if key != last_round:
                    last_round = key; reset_tracker.set()
                return
            if msg.topic.endswith('/cmd'):
                if isinstance(d.get('conf'), (int,float)) and 0 <= d['conf'] <= 1: a.conf = d['conf']
                print('[CMD]',d,flush=True); return
            if d.get('cam')==a.player:
                print('[VERIFY]',d,flush=True)
        except (ValueError,UnicodeError): pass
    client.on_connect=on_connect
    client.on_disconnect=on_disconnect
    client.on_message=on_message
    def publish_event(d):
        if not connected.is_set(): return False
        return client.publish(base+'/seal',json.dumps(d),qos=1).rc==mqtt.MQTT_ERR_SUCCESS
    def jpeg(img, quality):
        ok,buf=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,quality])
        if not ok: raise RuntimeError('JPEG encoding failed')
        return buf.tobytes()
    button=None
    if not a.no_button:
        from gpiozero import Button
        from gpiozero.pins.lgpio import LGPIOFactory
        button=Button(a.ready_pin,pull_up=True,bounce_time=.08,pin_factory=LGPIOFactory())
        button.when_pressed=lambda: inbox.put('ready')
    def ready():
        if not connected.is_set():
            print('[READY] MQTT not connected',flush=True); return
        payload = dict(cam=a.player,ready=True,t=time.time())
        info = client.publish(base+'/ready',json.dumps(payload) if a.ready_format=='json' else 'ready',qos=1)
        try:
            info.wait_for_publish(timeout=2)
            print('[READY]',base+'/ready', 'ACK' if info.is_published() else 'timeout',flush=True)
        except RuntimeError as exc: print('[READY]',exc,flush=True)

    frame_cond = threading.Condition()
    latest_frame = None
    frame_seq = 0
    capture_err = None

    def capture_loop():
        nonlocal latest_frame, frame_seq, capture_err
        try:
            while not stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    capture_err = RuntimeError('Camera read failed')
                    with frame_cond:
                        frame_cond.notify_all()
                    break
                with frame_cond:
                    latest_frame = frame
                    frame_seq += 1
                    frame_cond.notify_all()
        except Exception as exc:
            capture_err = exc
            with frame_cond:
                frame_cond.notify_all()

    def stream_loop():
        seen_seq = 0
        interval = 1.0 / a.fps
        next_frame = time.monotonic()
        while not stop_event.is_set():
            with frame_cond:
                frame_cond.wait_for(lambda: stop_event.is_set() or frame_seq != seen_seq, timeout=0.5)
                if stop_event.is_set():
                    break
                if frame_seq == seen_seq or latest_frame is None:
                    continue
                seen_seq = frame_seq
                frame = latest_frame
            now = time.monotonic()
            if not connected.is_set() or now < next_frame:
                continue
            next_frame = max(now, next_frame + interval)
            small = cv2.resize(frame, (a.stream_width, a.stream_height), interpolation=cv2.INTER_NEAREST)
            client.publish(base + '/video', jpeg(small, a.stream_quality), qos=0)

    client.on_connect_fail=lambda c,u: print('[MQTT] connection failed; retrying',a.broker,a.port,flush=True)
    print('[MQTT] connecting',a.broker,a.port,base,flush=True)
    client.connect_async(a.broker,a.port,10)
    client.loop_start()

    cap_thread = threading.Thread(target=capture_loop, daemon=True)
    str_thread = threading.Thread(target=stream_loop, daemon=True)
    cap_thread.start()
    str_thread.start()

    current=None; streak=0; blocked=None; release=0
    next_status=0.; tick=time.monotonic(); frames=0; fps=0.; seen_infer_seq=0
    print('[PLAYER] inference active; hub decides whether to accept seals',flush=True)
    try:
        while not stop_event.is_set():
            while not inbox.empty():
                inbox.get_nowait(); ready()
            if reset_tracker.is_set():
                reset_tracker.clear(); current=None; streak=0; blocked=None; release=0
            with frame_cond:
                frame_cond.wait_for(lambda: stop_event.is_set() or capture_err is not None or frame_seq != seen_infer_seq, timeout=0.5)
                if capture_err is not None:
                    raise capture_err
                if stop_event.is_set() or frame_seq == seen_infer_seq or latest_frame is None:
                    continue
                seen_infer_seq = frame_seq
                frame = latest_frame

            now=time.monotonic(); h,w=frame.shape[:2]
            side=max(1,int(min(h,w)*a.box_scale)); x=(w-side)//2; y=max(0,min(h-side,int(h*.52)-side//2))
            t=time.perf_counter()
            rgb=cv2.cvtColor(cv2.resize(frame[y:y+side,x:x+side],(224,224)),cv2.COLOR_BGR2RGB)
            inp=np.ascontiguousarray(((rgb.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1)[None])
            logits=np.asarray(infer(inp)).reshape(-1)
            if len(logits)!=len(names): raise RuntimeError('Model output and classes.txt mismatch')
            probs=np.exp(logits-logits.max()); probs/=probs.sum()
            i=int(probs.argmax()); label=names[i]; conf=float(probs[i]); ms=(time.perf_counter()-t)*1000
            active=label if label!='none' and conf>=a.conf else None
            if active is None:
                release+=1
                if release>=a.release_frames: blocked=None
            else: release=0
            if active is not None and active!=blocked:
                streak=streak+1 if current==active else 1; current=active
            else: streak=0; current=None
            if streak>=a.confirm_frames and connected.is_set():
                event=dict(cls=label,conf=round(conf,3),t=time.time(),jpg=base64.b64encode(jpeg(frame, a.quality)).decode('ascii'))
                if publish_event(event):
                    blocked=label; streak=0; current=None
                    print('[SEAL]',event['t'],label,round(conf,3),flush=True)
            frames+=1
            if now-tick>=2: fps=frames/(now-tick); frames=0; tick=now
            if connected.is_set() and now>=next_status:
                next_status=now+5
                client.publish(base+'/status',status(True,fps,ms,blocked),qos=1,retain=True)
            if not a.headless:
                view=frame.copy()
                cv2.rectangle(view,(x,y),(x+side,y+side),(0,220,100) if active else (140,140,140),2)
                cv2.putText(view,f'{a.player} {label} {conf:.2f} {ms:.1f}ms',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
                cv2.imshow('D3-G test',view)
                k=cv2.waitKey(1)&255
                if k in (27,ord('q')): break
                if k==32: ready()
    except KeyboardInterrupt: pass
    finally:
        stop_event.set()
        with frame_cond:
            frame_cond.notify_all()
        if button is not None: button.close()
        cap.release()
        if not a.headless: cv2.destroyAllWindows()
        if connected.is_set():
            try: client.publish(base+'/status',status(False),qos=1,retain=True).wait_for_publish(timeout=2)
            except (RuntimeError,ValueError): pass
        client.disconnect(); client.loop_stop()

if __name__=='__main__': main()
