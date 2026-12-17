"""Small CC0/CC BY bug acquisition pilot. Never accept broad Hemiptera."""
from v2_acquire import EX
from urllib.parse import urlencode,urlparse
import urllib.request as req
import hashlib,json,time

SPECIES=["Palomena prasina","Dolycoris baccarum","Coreus marginatus","Picromerus bidens",
         "Lygus pratensis","Gerris lacustris","Pentatoma rufipes","Rhaphigaster nebulosa"]


def query(endpoint,**params):
    with req.urlopen("https://api.gbif.org/v1/"+endpoint+"?"+urlencode(params),timeout=20) as f:
        return json.load(f)


def collect():
    dest=EX/"gbif"
    dest.mkdir(exist_ok=True)
    for taxon in SPECIES:
        count=0
        hosts=set()
        try:
            m=query("species/match",name=taxon)
            if m.get("order")!="Hemiptera" or m.get("canonicalName")!=taxon or m.get("status")!="ACCEPTED":
                print("unresolved",taxon,flush=True)
                continue
            page=query("occurrence/search",taxon_key=m["usageKey"],media_type="StillImage",
                       country="DE",limit=200,basis_of_record="HUMAN_OBSERVATION")
            for row in page["results"]:
                if row.get("species")!=taxon or not row.get("eventDate") or not row.get("recordedBy"):
                    continue
                for media in row["media"]:
                    url=media.get("identifier","")
                    license=(media.get("license") or "").replace("http://","https://").rstrip("/")
                    hosts.add(urlparse(url).hostname)
                    if license not in ("https://creativecommons.org/licenses/by/4.0",
                                       "https://creativecommons.org/publicdomain/zero/1.0"):
                        continue
                    if not url.startswith("https://") or urlparse(url).hostname not in (
                            "inaturalist-open-data.s3.amazonaws.com","static.inaturalist.org",
                            "observation.org","waarneming.nl","images.observation.org"):
                        continue
                    try:
                        with req.urlopen(url,timeout=10) as f:
                            image=f.read(3000001)
                        if not image.startswith(b"\xff\xd8") or len(image)>3000000:
                            continue
                        h=hashlib.sha256(image).hexdigest()
                        with (dest/(h+".jpg")).open("xb") as f:
                            f.write(image)
                        with (dest/(h+".json")).open("x") as f:
                            json.dump(dict(sha256=h,media=media,license=license,source="GBIF",
                                taxon=taxon,candidate="bug",member=url,occurrence=row["key"],
                                dataset=row["datasetKey"],date=row["eventDate"],
                                author=row["recordedBy"],observation=row.get("occurrenceID")),f,indent=2)
                        count+=1
                        time.sleep(.15)
                        break
                    except OSError as e:
                        print(str(e)[:100],flush=True)
                if count>=5:
                    break
            print(taxon,count,hosts,flush=True)
        except Exception as exc:
            print(taxon,repr(exc),flush=True)


if __name__=="__main__":
    collect()
