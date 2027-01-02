"""The YOLO11n model for pictures of 640x384, made in memory from the one for 640x640.

A picture is 640x360, so 44% of a square input was empty border. Without it the detector
took 29 ms instead of 80 on an AMD Vega 11 (2 January 2027). Of 2,316 players in 189
pictures 2,286 were found at the same place; of the 30 others one had been a sure one.

Only what depends on the size of the input is changed: two shapes inside the attention
block, and the centres and strides of the cells. The rows left out are counted in the
centres, so that the output has the same coordinates as that of the square model.
"""
import numpy as np

ROWS,COLUMNS = 384,640
CUT = 128           # rows of the square input above the part that is left


def varint(data,i):
    shift = value = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte&127)<<shift
        shift += 7
        if byte<128:
            return value,i


def number(value):
    out = bytearray()
    while True:
        out.append(value&127|(128 if value>127 else 0))
        value >>= 7
        if not value:
            return bytes(out)


def fields(data):
    """Number, kind and content of every field of a protobuf message."""
    i = 0
    while i<len(data):
        key,i = varint(data,i)
        kind = key&7
        if kind==0:
            value,i = varint(data,i)
        else:
            if kind==2:
                size,i = varint(data,i)
            elif kind in (1,5):
                size = 8 if kind==1 else 4
            else:
                raise ValueError("Isi model tidak dikenal")
            value = data[i:i+size]
            i += size
        yield key>>3,kind,value


def field(n,kind,value):
    return number(n<<3|kind)+(number(value) if kind==0 else number(len(value))+value if kind==2 else value)


def cells():
    """Centres and strides of the cells, in the order of the output."""
    x,y,strides = [],[],[]
    for stride in (8,16,32):
        rows,columns = ROWS//stride,COLUMNS//stride
        x.append(np.tile(np.arange(columns)+.5,rows))
        y.append(np.repeat(np.arange(rows)+.5+CUT//stride,columns))
        strides.append(np.full(rows*columns,stride))
    return (np.stack((np.concatenate(x),np.concatenate(y)))[None].astype(np.float32),
            np.concatenate(strides)[None].astype(np.float32))


def flat(data):
    """The bytes of the model for 640x640 -> those of the model for 640x384."""
    centres,strides = cells()
    n = strides.size
    shape = lambda *v:((len(v),),np.array(v,np.int64).tobytes())
    attention,head = "/model.10/m/m.0/attn/","/model.23/"
    new = {attention+"Constant_output_0":shape(1,2,128,(ROWS//32)*(COLUMNS//32)),
           attention+"Constant_3_output_0":shape(1,128,ROWS//32,COLUMNS//32),
           head+"dfl/Constant_output_0":shape(1,4,16,n),head+"dfl/Constant_1_output_0":shape(1,4,n),
           head+"Constant_9_output_0":(centres.shape,centres.tobytes()),head+"Constant_10_output_0":(centres.shape,centres.tobytes()),
           head+"Constant_12_output_0":(strides.shape,strides.tobytes())}

    def tensor(old):
        parts = list(fields(old))
        name = next((v.decode() for f,_,v in parts if f==8),"")
        if name not in new:
            return old
        dims,raw = new.pop(name)
        return b"".join([*(field(1,0,d) for d in dims),*(field(*p) for p in parts if p[0] in (2,8)),field(9,2,raw)])

    def described(old,dims):
        name = next(v for f,_,v in fields(old) if f==1)
        size = b"".join(field(1,2,field(1,0,d)) for d in dims)
        return field(1,2,name)+field(2,2,field(1,2,field(1,0,1)+field(2,2,size)))

    def graph(old):
        out = []
        for f,kind,value in fields(old):
            if f==13:           # sizes noted inside the graph, which no longer hold
                continue
            value = (tensor(value) if f==5 else described(value,(1,3,ROWS,COLUMNS)) if f==11 else
                     described(value,(1,84,n)) if f==12 else value)
            out.append(field(f,kind,value))
        return b"".join(out)

    made = b"".join(field(f,kind,graph(v) if f==7 else v) for f,kind,v in fields(data))
    if new:
        raise ValueError("Model ini tidak bisa dipersempit")
    return made
