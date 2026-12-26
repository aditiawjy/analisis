"""Rekam suara jendela pertandingan saja, bukan suara lain di komputer.

Windows 10 versi 2004 ke atas bisa memberi suara satu program beserta anak
prosesnya. Musik, telepon, dan notifikasi dari program lain tidak ikut.
"""
import csv
import ctypes
import threading
import time
import wave
from ctypes import wintypes
from pathlib import Path

RATE = 16000            # cukup untuk sorakan, peluit, dan ucapan
GAP = .004              # detik; jeda sependek apa pun diisi di tempatnya, jangan menumpuk
LONGEST = 30.           # detik sunyi yang diisi; lebih lama berarti berkas baru
QUIET = 60.             # detik tanpa suara sebelum memberi tahu pengguna
COLUMNS = ["berkas","detik_mulai","waktu_mulai","contoh_per_detik"]


class GUID(ctypes.Structure):
    _fields_ = [("a",ctypes.c_uint32),("b",ctypes.c_uint16),("c",ctypes.c_uint16),("d",ctypes.c_ubyte*8)]

    def __init__(self,text):
        super().__init__()
        parts = text.split("-")
        self.a,self.b,self.c = (int(p,16) for p in parts[:3])
        self.d[:] = bytes.fromhex(parts[3]+parts[4])


class Format(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("tag",ctypes.c_uint16),("channels",ctypes.c_uint16),("rate",ctypes.c_uint32),
                ("bytes",ctypes.c_uint32),("align",ctypes.c_uint16),("bits",ctypes.c_uint16),("extra",ctypes.c_uint16)]


class Activation(ctypes.Structure):
    _fields_ = [("kind",ctypes.c_int),("pid",ctypes.c_uint32),("mode",ctypes.c_int)]


class Variant(ctypes.Structure):
    _fields_ = [("kind",ctypes.c_uint16),("reserved",ctypes.c_uint16*3),
                ("size",ctypes.c_uint32),("data",ctypes.c_void_p)]


UNKNOWN = GUID("00000000-0000-0000-C000-000000000046")
AGILE = GUID("94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90")
HANDLER = GUID("41D949AB-9862-444A-80F6-C261334DA5EB")
CLIENT = GUID("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")
CAPTURE = GUID("C8ADBD64-E71E-48A0-A4DE-185C395CD317")
NO_INTERFACE = -2147467262


def call(this,index,*arguments):
    """Method number index of a COM object; arguments are (type, value) pairs."""
    table = ctypes.cast(this,ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    method = ctypes.WINFUNCTYPE(ctypes.c_long,ctypes.c_void_p,*(kind for kind,_ in arguments))(table[index])
    result = method(this,*(value for _,value in arguments))
    if result<0:
        raise OSError(f"kode {result&0xffffffff:08x}")
    return result


def release(this):
    if this:
        table = ctypes.cast(this,ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        ctypes.WINFUNCTYPE(ctypes.c_ulong,ctypes.c_void_p)(table[2])(this)


class Waiter:
    """The small COM object Windows calls once the sound of the program is ready."""
    def __init__(self):
        self.done = threading.Event()
        pointer = ctypes.c_void_p
        query = ctypes.WINFUNCTYPE(ctypes.c_long,pointer,ctypes.POINTER(GUID),ctypes.POINTER(pointer))
        count = ctypes.WINFUNCTYPE(ctypes.c_ulong,pointer)
        ready = ctypes.WINFUNCTYPE(ctypes.c_long,pointer,pointer)

        def ask(this,wanted,out):
            if bytes(wanted[0]) in (bytes(UNKNOWN),bytes(AGILE),bytes(HANDLER)):
                out[0] = this
                return 0
            out[0] = None
            return NO_INTERFACE

        def finished(this,operation):
            self.done.set()
            return 0
        # Kept alive here for as long as Windows may call them.
        self.functions = query(ask),count(lambda this:2),count(lambda this:1),ready(finished)
        self.table = (pointer*4)(*(ctypes.cast(f,pointer) for f in self.functions))
        self.object = (pointer*1)(ctypes.cast(self.table,pointer))
        self.pointer = ctypes.cast(self.object,pointer)


class ProgramSound:
    """16-bit mono sound of one program and its children. Use from one thread."""
    def __init__(self,pid,rate=RATE):
        self.client = self.reader = self.event = None
        self.kernel = ctypes.WinDLL("kernel32",use_last_error=True)
        self.kernel.CreateEventW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE,wintypes.DWORD]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        ctypes.WinDLL("ole32").CoInitializeEx(None,0)
        try:
            self._open(pid,rate)
        except Exception:
            self.close()
            raise

    def _open(self,pid,rate):
        library = ctypes.WinDLL("mmdevapi")
        wanted = Activation(1,pid,0)
        variant = Variant(65,(ctypes.c_uint16*3)(),ctypes.sizeof(wanted),ctypes.addressof(wanted))
        self.waiter,operation = Waiter(),ctypes.c_void_p()
        activate = library.ActivateAudioInterfaceAsync
        activate.restype = ctypes.c_long
        activate.argtypes = [wintypes.LPCWSTR,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        result = activate("VAD\\Process_Loopback",ctypes.byref(CLIENT),ctypes.byref(variant),
                          self.waiter.pointer,ctypes.byref(operation))
        if result<0:
            raise OSError(f"kode {result&0xffffffff:08x}")
        try:
            if not self.waiter.done.wait(5):
                raise OSError("Windows tidak menjawab")
            state,client = ctypes.c_long(),ctypes.c_void_p()
            call(operation,3,(ctypes.c_void_p,ctypes.byref(state)),(ctypes.c_void_p,ctypes.byref(client)))
            if state.value<0:
                raise OSError(f"kode {state.value&0xffffffff:08x}")
        finally:
            release(operation)
        self.client = client
        form = Format(1,1,rate,rate*2,2,16,0)
        # Shared mode; loopback, event driven, converted to the wanted format.
        call(client,3,(ctypes.c_int,0),(ctypes.c_uint32,0x20000|0x40000|0x80000000|0x08000000),
             (ctypes.c_longlong,2000000),(ctypes.c_longlong,0),(ctypes.c_void_p,ctypes.byref(form)),(ctypes.c_void_p,None))
        self.event = self.kernel.CreateEventW(None,False,False,None)
        call(client,13,(wintypes.HANDLE,self.event))
        reader = ctypes.c_void_p()
        call(client,14,(ctypes.c_void_p,ctypes.byref(CAPTURE)),(ctypes.c_void_p,ctypes.byref(reader)))
        self.reader = reader
        call(client,10)

    def read(self,wait=.2):
        """Packets that are ready: (time on the clock of perf_counter, samples as bytes)."""
        self.kernel.WaitForSingleObject(self.event,int(1000*wait))
        found = []
        while True:
            size = ctypes.c_uint32()
            call(self.reader,5,(ctypes.c_void_p,ctypes.byref(size)))
            if not size.value:
                return found
            data,count,flags = ctypes.c_void_p(),ctypes.c_uint32(),ctypes.c_uint32()
            place,stamp = ctypes.c_uint64(),ctypes.c_uint64()
            call(self.reader,3,*((ctypes.c_void_p,ctypes.byref(q)) for q in (data,count,flags,place,stamp)))
            length = 2*count.value
            sound = bytes(length) if flags.value&2 or not data.value else ctypes.string_at(data.value,length)
            call(self.reader,4,(ctypes.c_uint32,count.value))
            found.append((stamp.value/1e7 if not flags.value&4 else time.perf_counter()-count.value/RATE,sound))

    def close(self):
        if self.client and self.reader:
            try:
                call(self.client,11)
            except OSError:
                pass
        release(self.reader)
        release(self.client)
        if self.event:
            self.kernel.CloseHandle(self.event)
        self.client = self.reader = self.event = None


class Track:
    """One WAV file whose length follows the clock, with its start on record."""
    def __init__(self,folder,start,rate=RATE):
        self.rate = rate
        number = 1
        while (folder/f"suara_{number}.wav").exists():
            number += 1
        self.path = folder/f"suara_{number}.wav"
        self.start,self.written = start,0
        self.file = wave.open(str(self.path),"wb")
        self.file.setnchannels(1)
        self.file.setsampwidth(2)
        self.file.setframerate(rate)
        index = folder/"suara.csv"
        fresh = not index.exists()
        with index.open("a",newline="",encoding="utf-8") as file:
            table = csv.writer(file)
            if fresh:
                table.writerow(COLUMNS)
            clock = time.strftime("%H:%M:%S",time.localtime(time.time()-(time.monotonic()-start)))
            table.writerow([self.path.name,f"{start:.3f}",clock,rate])

    def add(self,at,sound):
        """False when the sound was away too long to fill the gap with silence."""
        late = at-self.start-self.written/self.rate
        if late>LONGEST:
            return False
        if late>GAP:
            silence = round(late*self.rate)
            self.file.writeframes(bytes(2*silence))
            self.written += silence
        # The length in the header stays right even if the monitor is killed.
        self.file.writeframes(sound)
        self.written += len(sound)//2
        return True

    def close(self):
        self.file.close()


class SoundRecorder:
    """Keeps the sound next to the pictures of the match, on the same clock.

    program: called often, gives the process that shows the match or None.
    place: gives the folder of the current match, or None to save nothing.
    """
    def __init__(self,program,place,source=ProgramSound):
        self.program,self.place,self.source = program,place,source
        self.saved = 0.
        self.heard = False
        self.problem = ""
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run,daemon=True)
        self.thread.start()

    def _say(self,text):
        print(text,flush=True)

    def _run(self):
        failures = 0
        while not self.stopping.is_set():
            pid = self.program()
            if not pid:
                self.stopping.wait(.5)
                continue
            sound = None
            try:
                sound = self.source(pid)
                self._listen(sound,pid)
                failures = 0
            except Exception as error:      # sound must never disturb the analysis
                failures += 1
                if failures>=3:
                    self.problem = str(error)
                    self._say(f"Perekam suara berhenti: {error}. Gambar dan analisis tetap jalan.")
                    return
                self.stopping.wait(3)
            finally:
                if sound:
                    sound.close()

    def _listen(self,sound,pid):
        track = folder = None
        began = time.monotonic()
        # Pictures carry time.monotonic(), Windows stamps sound with perf_counter.
        # Taken once: monotonic() moves in steps of 16 ms.
        shift = began-time.perf_counter()
        waiting = []
        try:
            while not self.stopping.is_set() and self.program()==pid:
                packets = sound.read()
                now = self.place()
                if now!=folder:
                    if track:
                        track.close()
                    track,folder = None,now
                if folder is None:
                    continue
                if self.heard is False and time.monotonic()-began>QUIET:
                    self.heard = None
                    self._say("Suara pertandingan tidak terdengar. Periksa apakah video atau tab SABA dibisukan.")
                waiting += packets
                # A few writes per second are plenty.
                if sum(len(data) for _,data in waiting)<RATE:
                    continue
                for at,data in self._joined(waiting):
                    if track is None or not track.add(at+shift,data):
                        if track:
                            track.close()
                        track = Track(folder,at+shift)
                        track.add(at+shift,data)
                    self.saved += len(data)/2/RATE
                    if not self.heard and data.strip(b"\0"):
                        self.heard = True
                        self._say("Suara pertandingan terdengar dan ikut direkam.")
                waiting = []
        finally:
            if track:
                track.close()

    @staticmethod
    def _joined(packets):
        """Packets that follow each other without a pause, put together."""
        found = []
        for at,data in packets:
            if found and abs(at-found[-1][0]-len(found[-1][1])/2/RATE)<=GAP:
                found[-1][1].extend(data)
            else:
                found.append((at,bytearray(data)))
        return found

    def close(self):
        self.stopping.set()
        self.thread.join(5)
        if self.saved:
            self._say(f"Suara pertandingan: {self.saved/60:.1f} menit disimpan.")

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
