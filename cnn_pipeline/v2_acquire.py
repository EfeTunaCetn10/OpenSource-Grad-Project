"""Select only four candidate taxa from the InsectDCT train archive."""
import json
import struct
import zlib
from pathlib import Path
from collections import defaultdict
import urllib.request
import hashlib

EX=Path(__file__).resolve().parent/"data_external/v4a_v2"
URL="https://zenodo.org/records/21154490/files/classifierTrainV6.zip?download=1"
TARGETS={"Sarcophagidae":"fly_sarco","Sphaerophoria":"hfly_sphaero",
         "Rhagonycha":"beetle","Hemiptera":None}


def inventory(b):
    i=0
    groups=defaultdict(list)
    while b[i:i+4]==b"PK\x01\x02":
        n,x,c=struct.unpack_from("<HHH",b,i+28)
        path=b[i+46:i+46+n].decode()
        offset=struct.unpack_from("<I",b,i+42)[0]
        method=struct.unpack_from("<H",b,i+10)[0]
        crc,size,raw=struct.unpack_from("<III",b,i+16)
        if offset==0xffffffff:
            ext=b[i+46+n:i+46+n+x]
            while ext:
                tag,length=struct.unpack_from("<HH",ext)
                if tag==1:
                    offset=struct.unpack_from("<Q",ext,4)[0]
                    break
                ext=ext[4+length:]
        for taxon in TARGETS:
            if taxon in path and path.lower().endswith(".jpg") and path.split("/")[1]!="GBIF":
                groups[taxon,path.split("/")[1]].append((offset,size,method,crc,raw,path))
        i+=46+n+x+c
    return groups


def main():
    groups=inventory((EX/"directory").read_bytes())
    out=EX/"insectdct"
    out.mkdir(exist_ok=True)
    for (taxon,source),entries in groups.items():
        record=out/f"{source}_{taxon}.json"
        if record.exists():
            continue
        start=min(entries)[0]
        last=max(entries)
        end=last[0]+last[1]+2048
        if end-start>16000000 or start==0xffffffff:
            raise ValueError("Unbounded range")
        try:
            chunk=bytearray()
            for left in range(start,end+1,3000000):
                right=min(end,left+2999999)
                req=urllib.request.Request(URL,headers={"Range":f"bytes={left}-{right}"})
                with urllib.request.urlopen(req,timeout=75) as response:
                    if response.status!=206 or not response.headers["Content-Range"].startswith(f"bytes {left}-{right}/"):
                        raise ValueError("Unexpected range")
                    block=response.read(right-left+1)
                    if len(block)!=right-left+1:
                        raise ValueError("Truncated range")
                    chunk.extend(block)
            items=[]
            for pos,size,mode,crc,raw,path in entries:
                j=pos-start
                if chunk[j:j+4]!=b"PK\x03\x04":
                    raise ValueError("Offset")
                n,x=struct.unpack_from("<HH",chunk,j+26)
                if chunk[j+30:j+30+n].decode()!=path or mode not in (0,8) or raw>5000000:
                    raise ValueError("Member")
                j+=30+n+x
                data=chunk[j:j+size]
                if mode==8:
                    data=zlib.decompress(data,-15)
                if len(data)!=raw or zlib.crc32(data)!=crc:
                    raise ValueError("CRC")
                h=hashlib.sha256(data).hexdigest()
                file=out/(h+".jpg")
                if not file.exists():
                    with file.open("xb") as f:
                        f.write(data)
                items.append(dict(member=path,sha256=h,size=raw,crc32=crc,source=source,
                                  taxon=taxon,candidate=TARGETS[taxon]))
            with record.open("x") as f:
                json.dump(items,f,indent=2)
            print(record.name,len(items),flush=True)
        except Exception as exc:
            print(source,taxon,repr(exc),flush=True)


if __name__=="__main__":
    main()
