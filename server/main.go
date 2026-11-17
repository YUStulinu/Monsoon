// Command monsoon-server serves forecast fields to the globe: a catalog,
// point values, and 256x256 Web Mercator PNG tiles rendered on demand.
//
//	go run . -data ../run/viz -web ../web -addr :8090
//
// The data directory holds catalog.json and one float32 file per field
// ([lead][lat][lon], latitudes ascending from -90, longitudes from 0).
package main

import (
	"flag"
	"log"
	"net/http"
)

func main() {
	data := flag.String("data", "../run/viz", "directory with catalog.json and the field files")
	web := flag.String("web", "../web", "the globe's static files")
	addr := flag.String("addr", ":8090", "listen address")
	flag.Parse()
	store, err := LoadStore(*data)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("%d fields from %s; listening on %s", len(store.Fields), *data, *addr)
	log.Fatal(http.ListenAndServe(*addr, NewServer(store, *web)))
}
