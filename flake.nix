{
  description = "Stateless RhythmNest occupancy counting service";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          python = pkgs.python3;
          source = pkgs.nix-gitignore.gitignoreSource [ ] ./.;
        in
        {
          default = python.pkgs.buildPythonApplication {
            pname = "rhythmnest-count";
            version = "0.1.0";
            pyproject = true;
            src = source;

            build-system = with python.pkgs; [ setuptools ];
            dependencies = with python.pkgs; [
              fastapi
              httpx
              json5
              pillow
              pydantic
              uvicorn
            ];

            nativeCheckInputs =
              (with python.pkgs; [
                mypy
                pytest
                pytest-asyncio
              ])
              ++ [ pkgs.ruff ];
            checkPhase = ''
              runHook preCheck
              pytest
              ruff check src tests
              mypy src
              runHook postCheck
            '';
            pythonImportsCheck = [ "rhythmnest_count" ];
            meta = {
              description = "Count room occupancy from camera snapshots with DeepSeek vision";
              longDescription = ''
                A stateless HTTP service that fetches camera snapshots, groups them by room,
                and asks the DeepSeek vision API for a plain-text occupancy conclusion.
              '';
              license = pkgs.lib.licenses.agpl3Only;
              maintainers = [ pkgs.lib.maintainers.Cryolitia ];
              platforms = pkgs.lib.platforms.linux;
              mainProgram = "rhythmnest-count";
            };
          };
        }
      );

      checks = forAllSystems (system: {
        default = self.packages.${system}.default;
      });

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          python = pkgs.python3;
          pythonEnvironment = python.withPackages (
            packages: with packages; [
              debugpy
              fastapi
              httpx
              json5
              mypy
              pillow
              pydantic
              pytest
              pytest-asyncio
              setuptools
              uvicorn
            ]
          );
        in
        {
          default = pkgs.mkShell {
            packages = [
              pythonEnvironment
              pkgs.ruff
            ];
          };
        }
      );
    };
}
