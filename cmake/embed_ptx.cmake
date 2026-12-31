file(READ "${INPUT}" PTX)
file(WRITE "${OUTPUT}" "R\"meshyni_ptx(\n${PTX}\n)meshyni_ptx\"\n")
