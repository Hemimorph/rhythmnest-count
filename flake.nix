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
          oss2V4 = python.pkgs.oss2.overridePythonAttrs (old: rec {
            version = "2.18.4";
            # The PyPI sdist omits two image fixtures referenced by upstream tests.
            doCheck = false;
            src = pkgs.fetchPypi {
              pname = old.pname;
              inherit version;
              hash = "sha256-vh56hxqMwmdyY2czMBfXgzPuj66IxyetYTlvWcHA5NA=";
            };
          });
        in
        {
          default = python.pkgs.buildPythonApplication {
            pname = "rhythmnest-count";
            version = "0.1.0";
            pyproject = true;
            src = source;

            build-system = with python.pkgs; [ setuptools ];
            dependencies =
              (with python.pkgs; [
                fastapi
                httpx
                json5
                pillow
                pydantic
                uvicorn
              ])
              ++ [ oss2V4 ];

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
              description = "Count room occupancy with Alibaba Cloud and DeepSeek vision";
              longDescription = ''
                A stateless HTTP service that concurrently calls Alibaba Cloud body counting
                and groups camera snapshots into DeepSeek vision requests.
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
          oss2V4 = python.pkgs.oss2.overridePythonAttrs (old: rec {
            version = "2.18.4";
            # The PyPI sdist omits two image fixtures referenced by upstream tests.
            doCheck = false;
            src = pkgs.fetchPypi {
              pname = old.pname;
              inherit version;
              hash = "sha256-vh56hxqMwmdyY2czMBfXgzPuj66IxyetYTlvWcHA5NA=";
            };
          });
          pythonEnvironment = python.withPackages (
            packages:
            (with packages; [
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
            ])
            ++ [ oss2V4 ]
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
