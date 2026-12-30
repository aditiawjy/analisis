"""Read the match from its own window, even when other windows cover it."""
import ctypes
import os
import time
from ctypes import wintypes

import cv2
import mss
import numpy as np


def full_speed():
    """Ask Windows not to move this program to the slow, saving cores. True when it agreed.

    It does so with a program that is not in front, and then a picture takes up
    to 1.7 times as long: too few of them to see short passes and headers.
    """
    class Throttling(ctypes.Structure):
        _fields_ = [(name,wintypes.ULONG) for name in ("version","control","state")]
    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = [wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
        wish = Throttling(1,1,0)        # version 1; decide about execution speed: no throttling
        return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(),4,ctypes.byref(wish),ctypes.sizeof(wish)))
    except (AttributeError,OSError):    # an older Windows, or another system
        return False


def turf_share(image):
    """Share of grass-coloured pixels in a BGR(A) image."""
    h,w = image.shape[:2]
    b,g,r = image[h//8:7*h//8:max(1,h//36),::max(1,w//64),:3].astype(np.int16).transpose(2,0,1)
    return float(((g>r+10)&(g>b+10)&(g>38)).mean())


COVERED = 6     # points against a video whose top is hidden; one that shows its whole frame comes first


def find_video(pictures):
    """(x, y, width, height) of the match inside a window, or None.

    The page around a video stands still while the camera moves, and the frame
    of the video is a straight edge on all four sides.
    """
    if len(pictures)<3 or len({p.shape for p in pictures})!=1:
        return None
    grays = [cv2.cvtColor(p[:,:,:3],cv2.COLOR_BGR2GRAY) for p in pictures]
    changes = sum((cv2.absdiff(a,b)>6).astype(np.uint8) for a,b in zip(grays,grays[1:]))
    moving = cv2.morphologyEx((changes>=2).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
    moving = cv2.morphologyEx(moving,cv2.MORPH_OPEN,np.ones((41,41),np.uint8))
    n,_,stats,_ = cv2.connectedComponentsWithStats(moving)
    if n<2:
        return None
    x,y,w,h,_ = map(int,max(stats[1:],key=lambda row:row[4]))
    if w<300 or h<160:
        return None
    mean = np.mean(grays,axis=0,dtype=np.float32)
    # Median contrast of whole columns and rows: paint and players vanish.
    across = np.median(np.abs(np.diff(mean[y+h//10:y+h-h//10],axis=1)),axis=0)
    down = np.median(np.abs(np.diff(mean[:,x+w//10:x+w-w//10],axis=0)),axis=1)

    H,W = mean.shape
    busy = [(changes[y+h//10:y+h-h//10]>=2).mean(axis=0),(changes[:,x+w//10:x+w-w//10]>=2).mean(axis=1)]

    def edges(line,active,at,size,inward):
        """Up to four straight edges near a side, strongest first, then the place where the movement starts."""
        if at<=3 or at>=size-3:
            return [0 if at<=3 else size]
        low,found = max(0,at-16),[]
        part = line[low:at+16].copy()
        while len(found)<4 and part.max()>=3:
            k = int(part.argmax())
            found.append(low+k+1)
            part[max(0,k-1):k+2] = 0
        # Dark stands beside a dark page hardly leave an edge.
        lively = np.flatnonzero(active[low:at+16]>.1)
        if len(lively):
            first = low+int(lively[0] if inward>0 else lively[-1]+1)
            if first not in found:
                found.append(first)
        return found

    def still(line,at,inward):
        """Penalty for an edge of the page itself: just inside it nothing moves, further in it does.

        Nothing at all: plain grey stands at the top of the video change a little.
        Less than an edge six dots inside the video costs by its shape.
        """
        near,deep = sorted((at,at+4*inward)),sorted((at+12*inward,at+60*inward))
        return 8*bool(line[max(0,near[0]):near[1]].mean()<min(.01,.3*line[max(0,deep[0]):deep[1]].mean()))

    def loose(line,at,inward):
        """Penalty for an edge inside the picture, like the boards: beyond it the video still moves.

        The line right beside the edge may be a blend of the video and the page.
        """
        a,b = sorted((at-inward,at-5*inward))
        return 8*bool(line[max(0,a):max(0,b)].mean()>.05) if max(0,a)<min(b,len(line)) else 0

    def sides(k,line,at,size,inward):
        """Each edge with the points against it."""
        return [(rank+still(busy[k],edge,inward)+loose(busy[k],edge,inward),edge)
                for rank,edge in enumerate(edges(line,busy[k],at,size,inward))]

    # The page may draw its own border close by; broadcasts are 16:9.
    options = [(abs(r-l-(b-t)*16/9)+cost_l+cost_r+cost_t+cost_b,l,r,t,b)
               for cost_l,l in sides(0,across,x,W,1) for cost_r,r in sides(0,across,x+w,W,-1)
               for cost_t,t in sides(1,down,y,H,1) for cost_b,b in sides(1,down,y+h,H,-1)]
    # Scrolled a little, the header of the page covers the top of the video. Its
    # whole height then follows from the width, or names and score are looked for too low.
    options += [(COVERED+cost_l+cost_r+cost_t+cost_b,l,r,b-tall,b)
                for cost_l,l in sides(0,across,x,W,1) for cost_r,r in sides(0,across,x+w,W,-1)
                for cost_t,t in sides(1,down,y,H,1) for cost_b,b in sides(1,down,y+h,H,-1)
                if (tall := round((r-l)*9/16)) and .02*tall<tall-(b-t)<=.3*tall and b-tall>=0]
    if not options:
        return None
    _,left,right,top,bottom = min(options)
    w,h = right-left,bottom-top
    if w<300 or not 1.68<w/max(1,h)<1.9 or turf_share(pictures[-1][top:bottom,left:right])<.45:
        return None
    return left,top,w,h


class Desktop:
    """Thin wrapper around the Win32 calls, replaced by a fake in tests."""
    def __init__(self):
        self.user = ctypes.WinDLL("user32")
        self.gdi = ctypes.WinDLL("gdi32")
        self.dwm = ctypes.WinDLL("dwmapi")
        hwnd,handle = wintypes.HWND,wintypes.HANDLE
        self.callback = ctypes.WINFUNCTYPE(wintypes.BOOL,hwnd,wintypes.LPARAM)
        for library,name,result,arguments in (
                (self.user,"WindowFromPoint",hwnd,[wintypes.POINT]),
                (self.user,"GetAncestor",hwnd,[hwnd,wintypes.UINT]),
                (self.user,"EnumWindows",wintypes.BOOL,[self.callback,wintypes.LPARAM]),
                (self.user,"IsWindow",wintypes.BOOL,[hwnd]),
                (self.user,"IsWindowVisible",wintypes.BOOL,[hwnd]),
                (self.user,"IsIconic",wintypes.BOOL,[hwnd]),
                (self.user,"GetWindowRect",wintypes.BOOL,[hwnd,ctypes.POINTER(wintypes.RECT)]),
                (self.user,"GetWindowThreadProcessId",wintypes.DWORD,[hwnd,ctypes.POINTER(wintypes.DWORD)]),
                (self.user,"ShowWindow",wintypes.BOOL,[hwnd,ctypes.c_int]),
                (self.user,"SetWindowPos",wintypes.BOOL,[hwnd,hwnd]+[ctypes.c_int]*4+[wintypes.UINT]),
                (self.user,"PrintWindow",wintypes.BOOL,[hwnd,handle,wintypes.UINT]),
                (self.user,"GetWindowDC",handle,[hwnd]),
                (self.user,"ReleaseDC",ctypes.c_int,[hwnd,handle]),
                (self.gdi,"CreateCompatibleDC",handle,[handle]),
                (self.gdi,"CreateCompatibleBitmap",handle,[handle,ctypes.c_int,ctypes.c_int]),
                (self.gdi,"SelectObject",handle,[handle,handle]),
                (self.gdi,"DeleteObject",wintypes.BOOL,[handle]),
                (self.gdi,"DeleteDC",wintypes.BOOL,[handle]),
                (self.gdi,"GetDIBits",ctypes.c_int,[handle,handle,wintypes.UINT,wintypes.UINT,
                                                   ctypes.c_void_p,ctypes.c_void_p,wintypes.UINT]),
                (self.dwm,"DwmGetWindowAttribute",ctypes.c_long,[hwnd,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD])):
            function = getattr(library,name)
            function.restype,function.argtypes = result,arguments

    def at(self,x,y):
        found = self.user.WindowFromPoint(wintypes.POINT(int(x),int(y)))
        return self.user.GetAncestor(found,2) if found else None

    def process(self,window):
        pid = wintypes.DWORD()
        self.user.GetWindowThreadProcessId(window,ctypes.byref(pid))
        return pid.value

    def own(self,window):
        return self.process(window)==os.getpid()

    def exists(self,window):
        return bool(self.user.IsWindow(window))

    def minimized(self,window):
        return bool(self.user.IsIconic(window))

    def rect(self,window):
        r = wintypes.RECT()
        self.user.GetWindowRect(window,ctypes.byref(r))
        return r.left,r.top,r.right,r.bottom

    def restore_behind(self,window):
        """Undo a minimise without taking focus or covering anything."""
        if self.minimized(window):
            self.user.ShowWindow(window,4)
            time.sleep(.1)
        self.lower(window)

    def lower(self,window):
        self.user.SetWindowPos(window,1,0,0,0,0,0x13)

    def windows(self):
        found = []

        def visit(window,_):
            cloaked = ctypes.c_int()
            self.dwm.DwmGetWindowAttribute(window,14,ctypes.byref(cloaked),4)
            if self.user.IsWindowVisible(window) and not cloaked.value and not self.minimized(window) and not self.own(window):
                found.append(window)
            return True
        self.user.EnumWindows(self.callback(visit),0)
        return found

    def picture(self,window):
        """The window's own content as BGRA, or None. Covering windows are absent."""
        left,top,right,bottom = self.rect(window)
        w,h = right-left,bottom-top
        if w<=0 or h<=0:
            return None
        source = self.user.GetWindowDC(window)
        if not source:
            return None
        memory = self.gdi.CreateCompatibleDC(source)
        bitmap = self.gdi.CreateCompatibleBitmap(source,w,h)
        previous = self.gdi.SelectObject(memory,bitmap)
        try:
            if not self.user.PrintWindow(window,memory,2):
                return None
            header = np.zeros(10,np.int32)
            header[:4] = 40,w,-h,1|(32<<16)
            image = np.empty((h,w,4),np.uint8)
            self.gdi.SelectObject(memory,previous)
            rows = self.gdi.GetDIBits(memory,bitmap,0,h,image.ctypes.data,header.ctypes.data,0)
            return image if rows==h else None
        finally:
            self.gdi.SelectObject(memory,previous)
            self.gdi.DeleteObject(bitmap)
            self.gdi.DeleteDC(memory)
            self.user.ReleaseDC(window,source)


class VideoSource:
    """Remember which window shows the match and keep reading that window."""
    def __init__(self,capture,area,desktop=None):
        self.capture,self.area = capture,area
        self.target = None
        self.home = self.size = None
        self.offset = (0,0)
        self.covered = False
        self.problem = ""
        self.last = None
        self.checked = self.scanned = float("-inf")
        self.turf_seen = None
        self.candidate = None
        self.suspects = {}
        self.restored = None
        self.failed = None
        self.chosen = dict(area)
        self.hunt = None
        self.hunted = float("-inf")
        self.proposal = None
        self.tried = []
        self.settle_by = None
        try:
            self.desktop = desktop or Desktop()
        except (AttributeError,OSError):
            self.desktop = None

    def program(self):
        """The process that shows the match, or None while no window is known."""
        window = self.target
        return self.desktop.process(window) or None if self.desktop and window else None

    def release(self,reason):
        print(f"Jendela video dilepas ({reason}). Mencari lagi.",flush=True)
        self.target = self.candidate = None
        self.offset = (0,0)
        self.covered = False
        self.problem = ""
        self.suspects = {}
        self.hunt = self.proposal = None

    def place(self,window,found):
        """Point the video area at the frame found inside the window."""
        left,top = self.desktop.rect(window)[:2]
        x,y,w,h = found
        self.area.update(left=left+x,top=top+y,width=w,height=h)
        print(f"Letak video disesuaikan: {w}x{h}.",flush=True)

    def look(self,window,now):
        """Gather a few pictures of one window; the frame once they suffice."""
        if self.hunt is None or self.hunt[0]!=window:
            self.hunt = window,[]
        image = self.desktop.picture(window)
        if image is not None:
            self.hunt[1].append(image)
        if image is not None and len(self.hunt[1])<6:
            return None
        found = find_video(self.hunt[1])
        self.hunt,self.hunted = None,now
        return found

    def align(self,now):
        """The page may be scrolled or the player resized after the lock."""
        if self.hunt is None and now-self.hunted<(20 if self.turf_seen==now else 5):
            return
        found = self.look(self.target,now)
        if found is None:
            if self.hunt is None:
                self.settle_by = None
            return
        left,top = self.desktop.rect(self.target)[:2]
        a = self.area
        x,y = a["left"]+self.offset[0]-left,a["top"]+self.offset[1]-top
        gap = np.abs(np.subtract((found[0],found[1],found[0]+found[2],found[1]+found[3]),
                                 (x,y,x+a["width"],y+a["height"]))).max()
        # A few dots too many already cut through the letters of the name plates.
        if gap<=2 or self.cut_off(found,(x,y,a["width"],a["height"])):
            self.proposal = self.settle_by = None
        elif self.proposal and np.abs(np.subtract(found,self.proposal)).max()<=(1 if gap<=10 else 4):
            self.place(self.target,found)
            self.home,self.offset,self.proposal = (left,top),(0,0),None
            self.settle_by = None
        else:
            # Moving the area needs the same answer twice in a row.
            self.proposal,self.hunted = found,float("-inf")

    @staticmethod
    def cut_off(found,present):
        """Only one side moved inwards, away from 16:9: a line in the picture, not its frame."""
        moved = np.subtract((found[0],found[1],-found[0]-found[2],-found[1]-found[3]),
                            (present[0],present[1],-present[0]-present[2],-present[1]-present[3]))
        shape = [abs(w-h*16/9) for _,_,w,h in (found,present)]
        return bool((np.abs(moved)<=2).sum()==3 and moved.max()>2 and shape[0]>shape[1]+2)

    def lock(self,window,now):
        self.target = window
        rect = self.desktop.rect(window)
        self.home,self.size = rect[:2],(rect[2]-rect[0],rect[3]-rect[1])
        self.offset = (0,0)
        self.turf_seen = now
        self.suspects = {}
        self.settle_by = now+8
        print("Jendela video ditemukan. Analisis tetap jalan walau tertutup jendela lain.",flush=True)

    def owners(self):
        """Top-level windows on screen over the (possibly moved) video area."""
        a = self.area
        x,y = a["left"]+self.offset[0],a["top"]+self.offset[1]
        return {self.desktop.at(x+a["width"]*i/10,y+a["height"]*j/10)
                for i in (.3,2.5,5,7.5,9.7) for j in (.3,2.5,5,7.5,9.7)}

    def cut(self,window,region,offset=(0,0),image=None):
        """Crop a screen region out of a window's own picture."""
        if image is None:
            image = self.desktop.picture(window)
        if image is None:
            return None
        left,top = self.desktop.rect(window)[:2]
        x,y = region["left"]+offset[0]-left,region["top"]+offset[1]-top
        if x<0 or y<0 or x+region["width"]>image.shape[1] or y+region["height"]>image.shape[0]:
            return None
        return image[y:y+region["height"],x:x+region["width"]].copy()

    def follow(self,now=None):
        """Refresh what is known about the window. Cheap; call every frame."""
        now = time.monotonic() if now is None else now
        if self.desktop is None or now-self.checked<.3:
            return
        self.checked = now
        if self.target is not None and self.failed is not None and now-self.failed>5:
            # The last good picture says nothing about a window we cannot read.
            self.failed = self.last = None
            self.release("gambarnya tidak bisa dibaca")
            return
        turf = self.last is not None and turf_share(self.last)>=.45
        if self.target is None:
            self.search(now,turf)
            return
        if not self.desktop.exists(self.target):
            self.release("ditutup")
            return
        if self.desktop.minimized(self.target):
            self.turf_seen = now
            if self.restored is None or now-self.restored>3:
                # A minimised window has no picture; behind the others it does.
                if self.restored is None:
                    print("Jendela video diperkecil. Dibuka lagi di belakang jendela lain.",flush=True)
                self.restored = now
                self.desktop.restore_behind(self.target)
            self.problem = "Jendela video diperkecil. Sedang dibuka lagi di belakang jendela lain."
            return
        if self.restored is not None and now-self.restored<.8:
            self.desktop.lower(self.target)
        left,top,right,bottom = self.desktop.rect(self.target)
        if (right-left,bottom-top)!=self.size:
            self.release("ukuran berubah")
            return
        self.offset = left-self.home[0],top-self.home[1]
        self.covered = self.owners()!={self.target}
        self.problem = ""
        if turf:
            self.turf_seen = now
        elif now-self.turf_seen>30:
            # Another tab, or the match moved to a different window.
            self.release("lapangan tidak terlihat 30 detik")
            return
        self.align(now)
        if self.settle_by is not None and now>self.settle_by:
            self.settle_by = None

    def search(self,now,turf):
        owners = self.owners()
        window = next(iter(owners)) if len(owners)==1 else None
        if turf and window and not self.desktop.own(window):
            if not self.candidate or self.candidate[0]!=window:
                self.candidate = window,now
            elif now-self.candidate[1]>=2:
                self.lock(window,now)
            return
        self.candidate = None
        if self.hunt is not None:
            window = self.hunt[0]
            if not self.desktop.exists(window) or self.desktop.minimized(window):
                self.hunt = None
                return
            found = self.look(window,now)
            if found:
                self.place(window,found)
                self.lock(window,now)
                self.settle_by = None
                self.covered = self.owners()!={window}
                self.tried = []
            return
        # Grass from two windows at once means the area no longer fits.
        if now-self.scanned<(.6 if self.suspects else 4):
            return
        # The screen shows something else: look for the match behind it.
        # Two different pictures of a pitch are needed, so a still photo fails.
        self.scanned = now
        previous,self.suspects = self.suspects,{}
        a = self.area
        for window in previous or self.desktop.windows():
            left,top,right,bottom = self.desktop.rect(window)
            if left>a["left"] or top>a["top"] or right<a["left"]+a["width"] or bottom<a["top"]+a["height"]:
                continue
            image = self.cut(window,a)
            if image is None or turf_share(image)<.45:
                continue
            old = previous.get(window)
            if old is not None and np.abs(image[::8,::8,:3].astype(np.int16)-old).mean()>.45:
                self.lock(window,now)
                self.covered = True
                return
            if old is None:
                self.suspects[window] = image[::8,::8,:3].astype(np.int16)
        if not self.suspects:
            self.start_hunt()

    def start_hunt(self):
        """The video is not at the chosen place: try windows showing grass."""
        green = []
        for window in self.desktop.windows():
            image = self.desktop.picture(window)
            if image is not None and turf_share(image)>=.08:
                green.append(window)
        if green:
            fresh = [w for w in green if w not in self.tried]
            if not fresh:
                self.tried,fresh = [],green
            self.tried.append(fresh[0])
            self.hunt = fresh[0],[]

    def translate(self,region):
        """Extra areas were chosen relative to the originally chosen video."""
        a,b = self.chosen,self.area
        if region is b or a==b:
            return region
        kx,ky = b["width"]/a["width"],b["height"]/a["height"]
        return dict(left=round(b["left"]+(region["left"]-a["left"])*kx),top=round(b["top"]+(region["top"]-a["top"])*ky),
                    width=max(1,round(region["width"]*kx)),height=max(1,round(region["height"]*ky)))

    def grab(self,region):
        """BGRA pixels of a screen region, taken from the video window."""
        image = None
        region = self.translate(region)
        if self.target is not None and not self.covered:
            # Another window may have come up since the last check.
            if self.desktop.minimized(self.target):
                raise mss.ScreenShotError("Jendela video diperkecil")
            self.covered = self.owners()!={self.target}
        if self.target is not None and self.covered:
            image = self.cut(self.target,region,self.offset)
            if image is None:
                if self.failed is None:
                    self.failed = time.monotonic()
                raise mss.ScreenShotError("Jendela video tidak dapat dibaca")
            self.failed = None
        else:
            moved = dict(region,left=region["left"]+self.offset[0],top=region["top"]+self.offset[1])
            image = np.asarray(self.capture.grab(moved))
            self.failed = None
        if region is self.area:
            self.last = image
            if self.covered and (image[::4,::4,:3].max(axis=2)>70).mean()<.12:
                self.problem = "Video tertutup dan tidak digambar. Tampilkan jendelanya, atau buka SABA lewat buka_saba.py."
        return image

    @property
    def settled(self):
        """False just after a lock, while the frame of the video is measured.

        A shifted area would show name plates where the pitch should be.
        """
        return self.target is None or self.settle_by is None

    @property
    def notice(self):
        """Why there is no match on screen, for the dashboard header."""
        if self.target is None and self.last is not None and turf_share(self.last)<.2:
            return "Video pertandingan tidak terlihat. Buka tab SABA."
        return ""
