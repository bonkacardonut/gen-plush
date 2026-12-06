# GenPlush web

```bash
npm install
npm run dev        # engine test page at http://localhost:5173
npm test           # engine unit tests
npm run samples    # run the engine on ../data, output in samples-out/
```

- `src/engine/`: the pattern engine, with no UI code. See [src/engine/README.md](src/engine/README.md).
- `src/dev/EngineTester.tsx`: a throwaway, unstyled test page. Replace it with the real UI.
