# rlinf chart

Helm packaging of a long-running RLinf training workload: a StatefulSet holding the GPU training
container and a separately restartable Dashboard sidecar, a headless Service giving Ray stable
per-pod DNS, and a persistent `/workspace` for code, checkpoints and logs.

The pod idles on `sleep infinity`. You exec in and launch training by hand, the same way you would
on a bare node. What the chart reproduces for you is everything around that: GPUs, disk, shared
memory, the dashboard and optional public routing.

The public entry point is optional and Volcengine-specific. It renders an APIG Ingress and, if
asked, an `APIGInstance` CRD. On any other cluster leave `apig.enabled=false`; everything else
still applies.

## Install

```bash
helm install rlinf ./docker/charts -n rlinf --create-namespace \
  --set image.tag=<tag> \
  --set persistence.storageClass=<block-storage-class>
```

That installs the pod, the disk and the dashboard, reachable in-cluster. APIG is off by default.

`image.tag` is required: the chart tracks no image version, so an empty tag fails at render time
rather than deploying something broken. `persistence.storageClass` defaults to `ebs-ssd`, a
Volcengine class name, so set it to a ReadWriteOnce class from your own cluster. A class that does
not exist there fails late: the claim never binds and the pod sits in Pending.

Keep the release name short and stable: object names, the PVC (`workspace-<release>-0`) and Ray's
per-pod DNS (`<release>-0.<release>.<ns>.svc`) are all derived from it. Renaming an existing
release strands its disk and starts on an empty one.

The namespace is deliberately outside the chart, which is what `--create-namespace` handles, so
`helm uninstall` can never take the whole namespace with it.

## Dashboard authentication

The dashboard serves HTTP Basic authentication from a Kubernetes Secret that you create before
installing. The chart never builds that Secret from values: Helm keeps values verbatim in the
release history, so a password passed that way stays readable to anyone who can run
`helm get values`.

```bash
kubectl create secret generic physical-ai-auth -n <namespace> \
  --from-literal=username=<user> \
  --from-literal=password=<password>
```

```yaml
dashboard:
  auth:
    enabled: true
    existingSecret: physical-ai-auth
```

The default keys are `username` and `password`; point `dashboard.auth.usernameKey` /
`dashboard.auth.passwordKey` elsewhere if the Secret uses different ones.

Create the Secret in the release's own namespace. Kubernetes does not let a pod reference a Secret
from another namespace, so sharing one credential across several components means creating a
Secret of the same name in each namespace that needs it. `physical-ai-auth` is the convention used
here for that reason.

Credentials are read when the dashboard container starts. To rotate them, update the data in the
same Secret, keeping the name and keys, then restart only that sidecar so the training process
keeps running:

```bash
kubectl exec -n <namespace> <release>-0 -c dashboard -- sh -c 'kill -TERM 1'
```

Enabling or disabling auth, renaming the Secret or its keys, or changing either image tag all
change the pod template and therefore recreate the whole pod. Do those while no training job is
running. `/healthz` stays unauthenticated and reports process liveness only; the UI, the API,
`/api/health`, SSE streams, media and the OpenAPI docs all require credentials.

Auth needs a dashboard image built from a commit that supports `RLINF_DASHBOARD_AUTH_MODE`. With
auth on, the startup probe asserts that the protected endpoint answers 401, so an older image that
ignores the Secret never becomes Ready.

## Defaults worth knowing

| Value | Default | Notes |
|---|---|---|
| `image.repository` | `rlinf/rlinf` | Training image; `image.tag` has no default and is required |
| `dashboard.enabled` | `true` | `false` drops the sidecar, its Service port and its APIG route |
| `dashboard.port` | `8420` | Sidecar HTTP port; also the Service port and APIG backend |
| `dashboard.auth.enabled` | `false` | Enables static Basic Auth from a Kubernetes Secret |
| `dashboard.logsPath` | `/workspace/RLinf/logs` | Scanned for runs; must match where training writes |
| `dshmSize` | `256Gi` | `/dev/shm`; the 64Mi container default causes "Bus error" |
| `persistence.storageClass` | `ebs-ssd` | Volcengine class name; any class must support ReadWriteOnce |
| `persistence.size` | `500Gi` | Block storage, mounted at `/workspace` |
| `resources` | 16C/128Gi → 60C/512Gi, 4 GPU | Measured for a 4-GPU pi0.5 run |
| `nodeSelector` | `{}` | No node pin; the GPU request is what schedules the pod |
| `apig.enabled` | `false` | No public entry point until you turn it on |

`dshmSize` is memory-backed and counts against `resources.limits.memory`, so keep it well under
that. Changing `dashboard.port` moves the container port, the Service port and the APIG backend
together.

## Public entry point (APIG)

APIG is off by default. Turning it on takes different values depending on how you get a gateway:

| Value | New gateway | Existing gateway | Notes |
|---|---|---|---|
| `dashboard.auth.enabled` | `true` | `true` | Required whenever APIG exposes the RLinf Dashboard |
| `dashboard.auth.existingSecret` | **required** | **required** | Pre-created Secret with the Basic credentials |
| `apig.enabled` | `true` | `true` | Off means no public entry point |
| `apig.create` | `true` | `false` | Picks which mode |
| `apig.subnetIds` | **required** | — | A subnet in this cluster's VPC |
| `apig.existingId` | **must stay empty** | **required** | Gateway instance id, from the APIG console |
| `apig.ingressClassName` | optional | **required** | Must match the class that gateway declares, or it never claims the Ingress |
| `apig.host` | recommended | recommended | Internal placeholder host, unique per gateway. Defaults to `<release>.apig.local` |
| `apig.ingressName` | optional | optional | Name of the Ingress object. Defaults to `<release>-apig` |
| `apig.retainOnDelete` | optional | — | `true` keeps the provisioned gateway on uninstall |

A missing value fails at render time with a message naming the value, rather than later as an
Ingress that never gets an address.

### A. Provision a new gateway

```yaml
dashboard:
  auth:
    enabled: true
    existingSecret: physical-ai-auth

apig:
  enabled: true
  create: true
  subnetIds:
    - subnet-xxxxxxxxxxxxxxxxxxxxx       # must be in this cluster's VPC
  host: rlinf.apig.test                  # internal placeholder, unique per gateway
```

One install is enough, and nothing has to be fed back into the values. Provisioning takes a few
minutes; watch it with:

```bash
kubectl get apiginstance <release>-apig
```

Once it reports `Running`, its id appears in `status.id`, and the Ingress picks the gateway up by
ingress class without that id ever being restated in the values.

⚠️ **Do not copy that id into `apig.existingId`.** `existingId` writes `spec.id`, which the CRD
treats as immutable, and the admission webhook then rejects every subsequent upgrade:

```text
spec.id: Forbidden: forbidden to update, old: , new: <id>
```

The release stays `failed` until the value is removed again. The chart refuses to render this
combination up front. `existingId` belongs to `create: false` only.

Gateway sizing (`instanceSpecCode`, `clbSpecCode`, `replicas`, `publicNetworkBillingType`,
`publicNetworkBandwidth`) is optional, and empty means the platform picks. To set it yourself,
`1c2g` (IPv4) with `traffic` billing and a 200 Mbps cap is plenty: the gateway proxies UI traffic
only, never training data.

⚠️ A gateway provisioned this way is **deleted by `helm uninstall`**, taking its `*.volceapi.com`
domain with it, and a reinstall comes back under a different name. Set `apig.retainOnDelete=true`
to keep it instead. Decide that before the uninstall and apply it with an upgrade: Helm reads the
retention annotation from the manifest stored in the release, so annotating the live object
afterwards does not save the gateway.

### B. Adopt an existing gateway

```yaml
dashboard:
  auth:
    enabled: true
    existingSecret: physical-ai-auth

apig:
  enabled: true
  create: false
  existingId: gd9xxxxxxxxxxxxxxxxxx      # instance id from the APIG console
  ingressClassName: apig                 # must match what that gateway declares
  host: rlinf.apig.test                  # must not collide with a host already on it
```

One step, and `helm uninstall` leaves the gateway alone. Use this for anything whose URL people
have bookmarked.

⚠️ The gateway's name in the APIG console is often not the name Kubernetes shows. The in-cluster
object is `<instance-id>-apig-instance`, while the console lists whatever the gateway was
originally named, often after whichever service created it. Match on the instance id.

## Notes

**The workspace claim cannot be resized through Helm.** `persistence.size` and `storageClass` live
in a `volumeClaimTemplate`, which Kubernetes forbids changing after creation, so an upgrade that
touches them is rejected. Resize by expanding the PVC directly, if the class supports online
expansion, and updating the value to match; or run `kubectl delete sts --cascade=orphan` (keeps
pods and PVCs) before reinstalling.

**The PVC survives uninstall.** `workspace-<release>-0` is left behind with all checkpoints, and a
reinstall rebinds it. Delete it by hand to reclaim the disk.

**APIG hosts are routing keys, not DNS.** The real URLs are auto-assigned `*.volceapi.com` domains,
visible only at <https://console.volcengine.com/veapig> → instance → Service list. `kubectl` cannot
read them. Never put an assigned `*.volceapi.com` name into `apig.host`.

**Verify APIG on its assigned domain.** Curling the CLB IP with a Host header answers 401 with
error code 010002 for every host, working ones included.

**Only the dashboard is published.** Nothing else in the pod gets a route; reach anything else with
`kubectl port-forward`.
